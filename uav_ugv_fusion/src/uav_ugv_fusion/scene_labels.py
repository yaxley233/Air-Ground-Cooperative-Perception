"""Source-derived surface labels and one 3D region representation.

Coordinates are Unreal world metres (Z up). These are auditable label candidates,
not a claim that material names, collision, or paint layers are verified visual GT.
"""
from __future__ import annotations
from collections import defaultdict, deque
import hashlib
import itertools
import json
import numpy as np


def material_label(mesh, material, rules):
    name = material.rsplit('.', 1)[-1]
    if any(name.endswith(s) for s in rules['excluded_material_suffixes']):
        return 0, 0., False
    for rule in rules['material_rules']:
        if rule['mesh_contains'] not in mesh:
            continue
        if 'material_suffixes' in rule and not any(name.endswith(s) for s in rule['material_suffixes']):
            continue
        return rules['classes'].index(rule['class']), rule['confidence'], rule.get('surface_validity') != 'masked_leaf_cards'
    return 0, 0., False


def layer_probabilities(weights, names, rules):
    weights = np.asarray(weights, float)
    if weights.ndim == 1:
        weights = weights[None]
    if np.any(~np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Paint weights must be finite and nonnegative')
    out = np.zeros((len(weights), len(rules['classes'])))
    for col, name in enumerate(names):
        out[:, rules['classes'].index(rules['landscape_layers'].get(name, 'unknown'))] += weights[:, col]
    total = out.sum(1)
    out[total == 0, 0] = 1
    return out / out.sum(1)[:, None]


def sample_surfaces(scene):
    rules = scene['rules']
    rng = np.random.default_rng(rules['seed'])
    blocks = []
    sources = []
    roi = np.asarray(scene['roi_xy_cm']) / 100
    count = 0
    for inst in scene['instances']:
        transform = np.asarray(inst['transform_cm'], float)
        mapping = inst['section_materials']
        if mapping is None:
            raise ValueError('Missing explicit section-to-material mapping for ' + inst['mesh'])
        for section in scene['meshes'][inst['mesh']]:
            slot = mapping[section['section']]
            material = inst['materials'][slot] if 0 <= slot < len(inst['materials']) else ''
            cls, confidence, valid = material_label(inst['mesh'], material, rules)
            vertices = np.asarray(section['vertices'], float)
            tris = np.asarray(section['triangles'], int).reshape(-1, 3)
            if len(vertices) == 0 or len(tris) == 0:
                continue
            world = (vertices @ transform[:, :3].T + transform[:, 3]) / 100
            triangles = world[tris]
            # Clip candidate triangles by their AABB before sampling a bounded ROI.
            lo, hi = triangles.min(1), triangles.max(1)
            keep = (hi[:,0] >= roi[0]) & (lo[:,0] <= roi[2]) & (hi[:,1] >= roi[1]) & (lo[:,1] <= roi[3])
            triangles = triangles[keep]
            cross = np.cross(triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0])
            area2 = np.linalg.norm(cross, axis=1)
            good = area2 > 1e-10
            triangles,cross,area2 = triangles[good],cross[good],area2[good]
            if not len(triangles):
                continue
            n = max(1, int(np.ceil(area2.sum()/2/rules['surface_spacing_m']**2)))
            if n > rules['max_surface_points']:
                raise ValueError('Surface sample budget exceeded; shrink ROI or increase spacing')
            chosen = rng.choice(len(triangles), n, p=area2/area2.sum())
            uv = rng.random((n,2))
            uv[uv.sum(1)>1] = 1-uv[uv.sum(1)>1]
            tri = triangles[chosen]
            points = tri[:,0] + uv[:,0,None]*(tri[:,1]-tri[:,0]) + uv[:,1,None]*(tri[:,2]-tri[:,0])
            inside = (points[:,0]>=roi[0])&(points[:,0]<=roi[2])&(points[:,1]>=roi[1])&(points[:,1]<=roi[3])
            points = points[inside]
            normals = (cross[chosen]/area2[chosen,None])[inside]
            probs = np.zeros((len(points),len(rules['classes'])))
            probs[:,cls] = 1
            source_index = len(sources)
            sources.append({'instance_id': inst['id'], 'source': inst['source'], 'mesh': inst['mesh'], 'material': material, 'kind':'thing', 'section':section['section']})
            blocks.append((points,normals,probs,np.full(len(points),confidence),np.full(len(points),valid),np.full(len(points),source_index)))
            count += len(points)
            if count > rules['max_surface_points']:
                raise ValueError('Total surface budget exceeded; shrink ROI or increase spacing')
    if scene['landscape']:
        ground = scene['landscape']
        points = np.asarray([g['point_cm'] for g in ground])/100
        probs = layer_probabilities([g['weights'] for g in ground],scene['landscape_layer_order'],rules)
        source_index = len(sources)
        sources.append({'instance_id':None,'source':'landscape_paint_weights','kind':'stuff'})
        blocks.append((points,np.asarray([g['normal'] for g in ground]),probs,np.full(len(points),.8),np.ones(len(points),bool),np.full(len(points),source_index)))
    if not blocks:
        raise ValueError('No surface samples')
    keys = ['points','normals','semantic_probability','confidence','geometry_valid','source_index']
    arrays = {k:np.concatenate([b[i] for b in blocks]) for i,k in enumerate(keys)}
    arrays['source_index'] = arrays['source_index'].astype(np.int32)
    return arrays, sources


def build_regions(arrays, sources, rules, scene_id):
    p = arrays['points']
    classes = arrays['semantic_probability'].argmax(1)
    voxel_size = rules['voxel_size_m']
    voxels = np.floor(p/voxel_size).astype(np.int64)
    groups = defaultdict(list)
    for i,(source,cls) in enumerate(zip(arrays['source_index'],classes)):
        src = sources[source]
        if src['kind'] == 'thing':
            key = ('thing',src['instance_id'],int(cls))
        else:
            key = ('stuff',*np.floor(p[i]/rules['stuff_region_size_m']).astype(int),int(cls))
        groups[key].append(i)
    regions = []
    point_region = np.full(len(p),-1,np.int32)
    offsets = list(itertools.product((-1,0,1),repeat=3))
    # Ground sampling is 0.5m; use a matching adjacency lattice, not a smaller
    # 0.25m voxel that would incorrectly split every terrain sample.
    for key, indices in sorted(groups.items(),key=lambda item:str(item[0])):
        adjacency = max(voxel_size,rules['terrain_spacing_m']*1.01) if key[0]=='stuff' else max(voxel_size,rules['surface_spacing_m']*2)
        cells = defaultdict(list)
        for i in indices:
            cells[tuple(np.floor(p[i]/adjacency).astype(int))].append(i)
        remaining = set(cells)
        while remaining:
            first = min(remaining); remaining.remove(first)
            queue = deque([first]); component=[]
            while queue:
                cell=queue.popleft(); component.extend(cells[cell])
                for delta in offsets:
                    neighbor=tuple(a+b for a,b in zip(cell,delta))
                    if neighbor in remaining:
                        # Preserve large surface-normal discontinuities in stuff.
                        if key[0]=='stuff':
                            na=arrays['normals'][cells[cell]].mean(0); nb=arrays['normals'][cells[neighbor]].mean(0)
                            if np.dot(na,nb) < .82*np.linalg.norm(na)*np.linalg.norm(nb):
                                continue
                        remaining.remove(neighbor); queue.append(neighbor)
            idx=np.asarray(sorted(component),int); pts=p[idx]; center=pts.mean(0)
            cov=(pts-center).T@(pts-center)/len(idx)
            eigen,vec=np.linalg.eigh(cov)
            normal=vec[:,0]
            avg_normal=arrays['normals'][idx].mean(0)
            if np.dot(normal,avg_normal)<0:normal=-normal
            valid_plane = len(idx)>=3 and eigen[1]>1e-10
            number=len(regions); point_region[idx]=number
            support_voxels = np.unique(voxels[idx], axis=0)
            identity=hashlib.sha256((scene_id+str(key)).encode()+support_voxels.astype('<i8').tobytes()).hexdigest()[:24]
            regions.append({'id':identity,'point_indices':idx.tolist(),
                'voxel_indices':support_voxels.tolist(),
                'centroid':center.tolist(),'covariance':cov.tolist(),'extent':np.ptp(pts,axis=0).tolist(),
                'normal':normal.tolist() if valid_plane else None,
                'roughness':float(np.sqrt(max(0,eigen[0]))) if valid_plane else None,
                'semantic_probability':arrays['semantic_probability'][idx].mean(0).tolist(),
                'rgb_descriptor':None,'source':{'agent':'scene_reference','time':None,'source_indices':np.unique(arrays['source_index'][idx]).tolist()},
                'visibility':{'state':'unobserved'},
                'confidence':float(arrays['confidence'][idx].mean()),
                'geometry_valid_fraction':float(arrays['geometry_valid'][idx].mean())})
    return regions,point_region


def quaternion_matrix(q):
    w,x,y,z=(float(q[k+'_val']) for k in ('w','x','y','z'))
    n=np.linalg.norm([w,x,y,z])
    if not np.isfinite(n) or n<1e-8:raise ValueError('Invalid camera quaternion')
    w,x,y,z=np.asarray([w,x,y,z])/n
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def visibility(points, depth, fov_degrees, camera_position, camera_orientation, tolerance=.25):
    """Camera/NED local coordinates; 0 unknown,1 visible,2 occluded,3 outside,4 inconsistent.

    DepthPlanar stores forward X, not radial range. Occlusion requires a valid
    closer depth; a missing depth is never interpreted as free space.
    """
    h,w=depth.shape
    f=w/(2*np.tan(np.deg2rad(fov_degrees)/2))
    cam=(points-camera_position)@quaternion_matrix(camera_orientation)
    forward=cam[:,0]
    uv=np.zeros((len(points),2),int)
    front=np.isfinite(cam).all(1)&(forward>1e-6)
    uv[front]=np.rint(np.column_stack((f*cam[front,1]/forward[front]+(w-1)/2,
                                    f*cam[front,2]/forward[front]+(h-1)/2))).astype(int)
    inside=front&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    status=np.full(len(points),3,np.uint8)
    idx=np.flatnonzero(inside); observed=depth[uv[idx,1],uv[idx,0]]
    finite=np.isfinite(observed)&(observed>0)&(observed<650)
    status[idx]=0
    diff=forward[idx]-observed
    status[idx[finite & (np.abs(diff)<=tolerance)]]=1
    status[idx[finite & (diff>tolerance)]]=2
    status[idx[finite & (diff < -tolerance)]]=4
    return status,uv
