"""Pre-mission physical goal placement. Scene truth never enters perception/planning."""
import math
import numpy as np
from controlled_scene import command


def rendered_surface(client, xy, ground_z, folder, template, semantic_policy=None):
    """Task-layout oracle only: virtual top-down capture, no vehicle teleport."""
    import copy
    from scipy.spatial.transform import Rotation
    from teleop.live_labels import request_snapshot
    from uav_ugv_fusion.recording import snapshot_camera
    from uav_ugv_fusion.geometry import transform_points
    pose=client.call('simGetObjectPose','Husky1',False)
    body=np.array([pose['position'][k] for k in ['x_val','y_val','z_val']])
    rb=Rotation.from_quat([pose['orientation'][k] for k in ['x_val','y_val','z_val','w_val']]).as_matrix()
    desired=np.array([*xy,ground_z-3.])
    local=rb.T@(desired-body)
    mount_rotation=rb.T@Rotation.from_euler('y',-90,degrees=True).as_matrix()
    roll,pitch,yaw=Rotation.from_matrix(mount_rotation).as_euler('xyz',degrees=True)
    request=copy.deepcopy(template);request['require_vehicle_sources']=False
    request['cameras']=[dict(name='Husky1',camera_name='goal_layout_only',width=512,height=512,fov=130.,
        mount_position_cm=(local*100*[1,1,-1]).tolist(),mount_pitch_yaw_roll=[float(pitch),float(yaw),float(roll)])]
    snapshot=request_snapshot('127.0.0.1',request,folder,timeout=180)
    camera=snapshot['request']['cameras'][0];tc,k=snapshot_camera(camera)
    depth=np.fromfile(folder/'Husky1_depth.r32f',dtype=np.float32).reshape(512,512)/100.
    yy,xx=np.indices(depth.shape);valid=np.isfinite(depth)&(depth>.05)&(depth<8.)
    rays=np.stack([(xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones_like(depth)],axis=-1)
    world=transform_points((rays*depth[...,None])[valid],tc)
    meta=dict(camera_pose=tc.tolist(),intrinsics=k.tolist(),camera=camera,
        depth_sha256=__import__('hashlib').sha256((folder/'Husky1_depth.r32f').read_bytes()).hexdigest(),
        scope='Virtual camera for goal layout only; no labels/geometry passed to planner; overhead occlusion rejects rather than certifies free')
    if semantic_policy:
        from uav_ugv_fusion.render_labels import decode_basecolor_ids,decode_snapshot,read_depth,validate_manifest
        validate_manifest(snapshot)
        raw=np.fromfile(folder/'Husky1_semantic.rgba32f',dtype='<f4').reshape(512,512,4)
        ld=read_depth(folder,'Husky1','label_depth',512,512,snapshot)
        decoded=decode_basecolor_ids(raw,ld,stride=4 if 'stride4' in snapshot['encoding'] else 1)
        checks=[read_depth(folder,'Husky1',k+'_depth',512,512,snapshot) for k in ('repeat','restored')]
        arrays,metrics=decode_snapshot(decoded,depth*100,snapshot['sources'],snapshot['request']['rules'],130.,checks)
        if not metrics['near_gate_passed']:raise RuntimeError('Goal-layout semantic reference did not pass its native quality gate')
        meta['_surface_classes']=arrays['semantic_class'][valid]
        meta['surface_class_policy']=semantic_policy
        meta['surface_class_quality']=metrics
    return world,meta


def rendered_footprint(world, meta, row, radius, bottom):
    """Check rays through the footprint, including foreground occlusion."""
    origin=np.asarray(meta['camera_pose'])[:3,3]
    delta=world-origin
    z=row['center_ground_z_ned_m']
    scale=np.divide(z-origin[2],delta[:,2],out=np.full(len(world),np.nan),where=np.abs(delta[:,2])>1e-8)
    ground_xy=origin[:2]+delta[:,:2]*scale[:,None]
    near=(scale>0)&(np.linalg.norm(ground_xy-row['xy'],axis=1)<=radius)
    height=-world[near,2]+z
    # A centered, vertical capture has approximately this many footprint pixels.
    expected=np.pi*(radius*np.asarray(meta['intrinsics'])[0,0]/abs(z-origin[2]))**2
    intrusion=height>bottom
    ignored=np.zeros(len(height),bool)
    if '_surface_classes' in meta:
        policy=meta['surface_class_policy']
        ignored=np.isin(meta['_surface_classes'][near],policy['classes'])&(height<=policy['maximum_height_m'])
        intrusion &= ~ignored
    stats=dict(render_pixels=int(near.sum()),render_expected_pixels=float(expected),
        render_intrusion_pixels=int(intrusion.sum()),render_allowed_vegetation_pixels=int(((height>bottom)&ignored).sum()),
        render_max_height_m=float(height.max()) if len(height) else None)
    return stats, bool(len(height)>=max(200,.95*expected) and not stats['render_intrusion_pixels'])


def select_goals(client, nominal, center_z, cfg, folder, runid, template=None):
    policy=cfg['goal_validation'];radius=cfg['ground']['car_radius_m']+policy.get('margin_m',.1)
    step=policy.get('search_step_m',.5);limit=policy.get('search_radius_m',4.)
    offsets=[(x*step,y*step) for x in range(-int(limit/step),int(limit/step)+1)
             for y in range(-int(limit/step),int(limit/step)+1) if math.hypot(x*step,y*step)<=limit+1e-6]
    offsets.sort(key=lambda d:(math.hypot(*d),abs(d[0]),d[0],d[1]))
    if 'nominal_goals_world_xy_m' in cfg:nominal=np.asarray(cfg['nominal_goals_world_xy_m'],float)
    if 'goals_world_xyz_m' in cfg:nominal=np.asarray(cfg['goals_world_xyz_m'])[:,:2];offsets=[(0.,0.)]
    selected=[];records=[]
    for index,original in enumerate(nominal):
        candidates=np.asarray(offsets)+original
        rays=[]
        support_offsets=[(0.,0.)]+[(radius*math.cos(a),radius*math.sin(a)) for a in np.arange(8)*math.pi/4]
        for j,xy in enumerate(candidates):
            for k,offset in enumerate(support_offsets):
                point=xy+offset
                rays.append(dict(id=f'{j}_{k}',kind='box',start_cm=[*map(float,point*100),-center_z*100+300],
                    end_cm=[*map(float,point*100),-center_z*100-500],half_extents_cm=[.5,.5,.5],pitch_yaw_roll_deg=[0,0,0]))
        reply=command(client,folder,f'goal{index}_support',runid,'query',queries=rays)
        hits={r['id']:r['result'] for r in reply['queries']};rows=[];sweeps=[]
        for j,xy in enumerate(candidates):
            h=[hits[f'{j}_{k}'] for k in range(len(support_offsets))]
            supported=all(v['hit'] and 'LandscapeHeightfieldCollisionComponent' in v['component'] and v['normal'][2]>.97 for v in h)
            heights=np.asarray([v['point_cm'][2]/100 for v in h])
            supported=supported and float(np.ptp(heights))<=policy.get('support_relief_m',.12)
            rows.append(dict(candidate=j,xy=xy.tolist(),offset_m=list(offsets[j]),support=supported,
                             support_actors=sorted(set(v['actor'] for v in h)),relief_m=float(np.ptp(heights)),
                             center_ground_z_ned_m=-float(heights[0]),clear=False))
            if not supported:continue
            bottom=float(heights.min())+policy.get('clearance_bottom_m',.12)
            top=float(heights.max())+cfg['ground']['car_height_m']
            z=(bottom+top)*50
            sweeps.append(dict(id=str(j),kind='box',start_cm=[*map(float,xy*100),z],
                end_cm=[*map(float,xy*100),z+.1],half_extents_cm=[radius*100,radius*100,(top-bottom)*50],pitch_yaw_roll_deg=[0,0,0]))
        if sweeps:
            reply=command(client,folder,f'goal{index}_clearance',runid,'query',queries=sweeps)
            for result in reply['queries']:
                j=int(result['id']);rows[j]['clear']=not result['result']['hit'];rows[j]['obstacle']=result['result']['actor']
        # Pawn collisions alone can miss sensor-only vegetation or render-only
        # rocks. A target is deliberately stricter than the driving policy:
        # require a visibly empty low volume as well, using the existing scene
        # Visibility channel. Overhead canopy above vehicle height is ignored.
        render_queries=[]
        spacing=policy.get('visibility_spacing_m',.15)
        offsets_visible=[(x,y) for x in np.arange(-radius,radius+.001,spacing)
                         for y in np.arange(-radius,radius+.001,spacing) if math.hypot(x,y)<=radius]
        for r in rows:
            if not (r['support'] and r['clear']):continue
            r['visible_low_hits']=0
            for k,offset in enumerate(offsets_visible):
                xy=np.asarray(r['xy'])+offset;height=-r['center_ground_z_ned_m']
                render_queries.append(dict(id=f"{r['candidate']}_{k}",kind='ray',
                    start_cm=[*map(float,xy*100),(height+cfg['ground']['car_height_m'])*100],
                    end_cm=[*map(float,xy*100),(height+policy.get('clearance_bottom_m',.12))*100]))
        if render_queries:
            reply=command(client,folder,f'goal{index}_visible_volume',runid,'query',queries=render_queries)
            for result in reply['queries']:
                if result['result']['hit']:
                    j=int(result['id'].split('_')[0]);rows[j]['visible_low_hits']+=1
                    rows[j]['clear']=False
                    rows[j]['visible_obstacle']=result['result']['actor']
        render_meta=None
        for r in rows:
            r['spacing_valid']=not selected or math.dist(r['xy'],selected[-1][:2])>=policy.get('minimum_sequential_spacing_m',0.)
            if not r['spacing_valid']:r['clear']=False
        if policy.get('rendered_surface_check',False):
            if template is None:raise ValueError('Rendered goal verification requires the capture template')
            for r in rows:r['physical_clear_before_render']=bool(r['support'] and r['clear'])
            world,render_meta=rendered_surface(client,original,rows[0]['center_ground_z_ned_m'],folder/f'goal{index}_render',template,policy.get('allowed_vegetation'))
            for r in rows:
                stats,clear=rendered_footprint(world,render_meta,r,radius,policy.get('clearance_bottom_m',.12))
                r.update(stats)
                if not clear:r['clear']=False
            # A shifted goal must also pass a view centered over that exact goal.
            # The second view can reveal a thin foreground surface hidden from
            # the nominal view; never silently accept a failed frozen goal.
            centered=rows
            if policy.get('retry_centered_occlusion'):
                centered=sorted((r for r in rows if r['physical_clear_before_render']),
                    key=lambda r:(not r['clear'],r['render_intrusion_pixels'],float(np.linalg.norm(r['offset_m'])),r['candidate']))
                centered=centered[:int(policy.get('maximum_centered_candidates',16))]
                for r in rows:r['clear']=False
            for r in centered:
                if not r['physical_clear_before_render'] or (not policy.get('retry_centered_occlusion') and not r['clear']):continue
                world,meta=rendered_surface(client,r['xy'],r['center_ground_z_ned_m'],folder/f"goal{index}_confirm{r['candidate']}",template,policy.get('allowed_vegetation'))
                stats,clear=rendered_footprint(world,meta,r,radius,policy.get('clearance_bottom_m',.12))
                meta.pop('_surface_classes',None)
                r['centered_check']=dict(**stats,clear=clear,evidence=meta)
                r['clear']=clear
                if clear:break
            render_meta.pop('_surface_classes',None)
        accepted=next((r for r in rows if r['support'] and r['clear']),None)
        records.append(dict(index=index,nominal_world_xy=original.tolist(),selected=accepted,candidates=rows,render_evidence=render_meta))
        if accepted is None:
            import json
            (folder/'rejected_goals.json').write_text(json.dumps(records,indent=2)+'\n')
            raise RuntimeError(f'No physically supported clear goal within {limit} m of goal {index+1}')
        selected.append([*accepted['xy'],accepted['center_ground_z_ned_m']])
    return np.asarray(selected),dict(policy=policy,records=records,
        scope='Static pre-mission Landscape support, Pawn box, Visibility rays, and optional top-down rendered depth; no GT map/path supplied to navigation; finite sampling and no global route reachability proof')
