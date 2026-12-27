"""Navigation-only terrain estimate from observed surfaces, without GT labels.

The lowest return keeps its actual XY. Local planes avoid assigning a corner's
height to a cell centre on sloping terrain. Missing or inconsistent support is
explicit; a plane is an estimate, not a certificate of traversability.
"""
import numpy as np
from scipy.ndimage import distance_transform_edt, grey_opening
from scipy.spatial import cKDTree


def terrain_planes(xyz, query_xy, cfg):
    xyz=np.asarray(xyz,dtype=float).reshape(-1,3)
    query_xy=np.asarray(query_xy,dtype=float).reshape(-1,2)
    count=len(query_xy)
    unknown = dict(height=np.full(count, np.nan), slope=np.full(count, np.nan),
                   residual=np.full(count, np.nan), support=np.zeros(count, bool),
                   anchors=np.zeros(count, np.int32), coefficients=np.zeros((count, 3)))
    xyz=xyz[np.isfinite(xyz).all(1)]
    if len(xyz)<6 or not count:return unknown
    cell = cfg.get('terrain_cell_m', .5)
    native_lower = None
    if cfg.get('terrain_library'):
        from .navigation_terrain_native import lower
        native_lower = lower(cfg['terrain_library'], xyz, cell)
    if native_lower is None:
        cells = np.floor(xyz[:, :2]/cell).astype(np.int64)
        origin = cells.min(0); ij = cells-origin; shape = ij.max(0)+1
        height = -xyz[:, 2]
        surface = np.full(tuple(shape), np.inf)
        np.minimum.at(surface, tuple(ij.T), height)
        lowest = height == surface[tuple(ij.T)]
        indices = np.full(tuple(shape), len(xyz), np.int64)
        np.minimum.at(indices, tuple(ij[lowest].T), np.flatnonzero(lowest))
    else:
        surface, indices = native_lower
    observed = np.isfinite(surface)
    nearest = distance_transform_edt(~observed, return_distances=False, return_indices=True)
    opened = grey_opening(surface[tuple(nearest)], size=(11, 11), mode='nearest')
    anchors = observed & (surface-opened <= cfg.get('terrain_anchor_margin_m', .25))
    source = indices[anchors]
    if len(source) < 6:
        return unknown
    distance, ids = cKDTree(xyz[source, :2]).query(query_xy, k=min(16, len(source)),
        workers=cfg.get('surface_workers', 1),
        distance_upper_bound=cfg.get('terrain_support_radius_m',1.5) if cfg.get('bounded_terrain_query') else np.inf)
    if cfg.get('bounded_terrain_query'):
        ids=np.minimum(ids,len(source)-1)
    if cfg.get('terrain_library'):
        from .navigation_terrain_native import fit
        return fit(cfg['terrain_library'], xyz[source], query_xy, distance, ids, cfg)
    points = xyz[source[ids]]
    offset = points[:, :, :2]-query_xy[:, None]
    design = np.concatenate([offset, np.ones((*offset.shape[:2], 1))], axis=2)
    values = -points[:, :, 2]
    used = distance <= cfg.get('terrain_support_radius_m', 1.5)
    base = used/np.maximum(distance, .2)**2
    weights = base.copy()
    # Symmetric residual rejection preserves ramps. It cannot resolve a broad
    # unobserved ground surface below vegetation; that limitation is reported.
    for iteration in range(3):
        if cfg.get('fast_terrain',False):
            normal = design.transpose(0,2,1)@(weights[:,:,None]*design)
            rhs = (design.transpose(0,2,1)@(weights*values)[:,:,None])[:,:,0]
        else:
            normal = np.einsum('nki,nk,nkj->nij', design, weights, design)
            rhs = np.einsum('nki,nk,nk->ni', design, weights, values)
        coefficients = np.linalg.solve(normal+np.eye(3)[None]*1e-8, rhs[..., None])[..., 0]
        error = values-((design@coefficients[:,:,None])[:,:,0] if cfg.get('fast_terrain',False) else np.einsum('nki,ni->nk', design, coefficients))
        if iteration < 2:
            weights = base*(np.abs(error) <= cfg.get('terrain_inlier_m', .15))
    n = (weights > 0).sum(1)
    rms = np.sqrt((weights*error**2).sum(1)/np.maximum(weights.sum(1), 1e-12))
    slope = np.linalg.norm(coefficients[:, :2], axis=1)
    # Two-dimensional support is required, not just many collinear returns.
    spread = np.linalg.eigvalsh(normal[:, :2, :2])[:, 0]
    support = (n >= 6) & (rms <= cfg.get('terrain_rms_m', .12)) & (spread > .05)
    ground = coefficients[:, 2].copy(); ground[~support] = np.nan
    return dict(height=ground, slope=slope, residual=rms, support=support,
                anchors=n.astype(np.int32), coefficients=coefficients)


def grid_planes(xyz, grid, cfg):
    # Explicit source-owned coordinates supplied by the layered adapter. Empty
    # means unknown; never fall back to a remote first-point association.
    if '_local_terrain_xyz' in cfg:
        xyz=cfg['_local_terrain_xyz']
    elif '_terrain_anchor_xyz' in cfg:
        xyz=cfg['_terrain_anchor_xyz']
    centers = grid.origin+(np.indices(grid.cost.shape).transpose(1, 2, 0)+.5)*grid.cell
    queries=centers.reshape(-1,2)
    if cfg.get('terrain_query_m'):
        # Terrain is smooth at the fitted scale; obstacle XY remains native.
        scale=cfg['terrain_query_m']
        keys,inverse=np.unique(np.floor(queries/scale).astype(np.int64),axis=0,return_inverse=True)
        fit_xy=(keys+.5)*scale
        coarse=terrain_planes(xyz,fit_xy,cfg)
        planes={k:v[inverse].copy() for k,v in coarse.items()}
        correction=np.sum(planes['coefficients'][:,:2]*(queries-fit_xy[inverse]),axis=1)
        planes['coefficients'][:,2]+=correction
        planes['height']+=correction
    else:
        planes = terrain_planes(xyz, queries, cfg)
    if '_ramp_ground_xyz' in cfg:
        from .ramp_surface import refine_planes
        refine_planes(planes, queries, cfg['_ramp_ground_xyz'], cfg)
    return centers, planes


def _qualified_geometry(xyz,ij,hag,candidate,shape,cfg,surface_ids):
    """Count spatial surfaces, never source rows or observation repetitions."""
    settings=cfg['material_confirmation'];rows=np.flatnonzero(candidate)
    counts=np.zeros(shape,np.uint32);maximum=np.zeros(shape,np.float32)
    hard=np.zeros(len(xyz),bool)
    if not len(rows):return hard,counts,maximum
    if cfg.get('obstacle_support_cell_m'):
        bins=np.floor(xyz[rows,:2]/cfg['obstacle_support_cell_m']).astype(np.int64)
    else:bins=ij[rows]
    if surface_ids is not None:
        identity=np.asarray(surface_ids)[rows]
    else:
        identity=np.floor(xyz[rows]/settings.get('spatial_surface_m',.1)).astype(np.int64)
    # A layered slot/region is one physical associated surface even when its
    # two sources have different XYZ. Old maps fall back to spatial voxels.
    _,first=np.unique(np.column_stack((bins,identity)),axis=0,return_index=True)
    _,inverse=np.unique(bins,axis=0,return_inverse=True)
    support_counts=np.bincount(inverse[first],minlength=int(inverse.max())+1)
    support_max=np.zeros(len(support_counts));np.maximum.at(support_max,inverse,hag[rows])
    accepted=(support_counts>=settings.get('obstacle_min_surfaces',2))
    accepted |= support_max>=settings.get('single_surface_hard_m',.5)
    hard[rows]=accepted[inverse]
    np.add.at(counts,tuple(ij[rows[first]].T),1)
    np.maximum.at(maximum,tuple(ij[rows].T),hag[rows])
    return hard,counts,maximum


def terrain_obstacles(xyz, ij, grid, label, cfg, terrain_xyz=None,
                      probability_groups=None,surface_ids=None):
    centers, planes = grid_planes(xyz if terrain_xyz is None else terrain_xyz, grid, cfg)
    shape = grid.cost.shape
    coeff = planes['coefficients'].reshape(*shape, 3)[tuple(ij.T)]
    xy = centers[tuple(ij.T)]
    ground = coeff[:, 2]+np.sum(coeff[:, :2]*(xyz[:, :2]-xy), axis=1)
    supported = planes['support'].reshape(shape)[tuple(ij.T)]
    hag = -xyz[:, 2]-ground
    flexible = np.isin(label, cfg['flexible_classes'])
    candidate = supported & (hag > cfg['step_m']) & (hag < cfg['car_height_m']) & ~flexible
    rigid_low = np.zeros(len(xyz), bool)
    if cfg.get('traversability_rule') in ['contact_v3', 'design_v4']:
        # Semantic identity alone cannot certify an object's physical size.
        # Keep the original classes, and expose this extra geometry constraint.
        rigid_low = supported & np.isin(label, cfg.get('rigid_contact_classes', [4,5,7,14,20,22]))
        rigid_low &= (hag > cfg.get('rigid_contact_height_m', .12)) & (hag < cfg['car_height_m'])
        bounded_soft = supported & np.isin(label, [13,16,17])
        bounded_soft &= (hag > cfg.get('soft_object_max_height_m', cfg['step_m'])) & (hag < cfg['car_height_m'])
        if cfg.get('traversability_rule') == 'design_v4':
            # User's simulated fallen branches / small rocks are sensor-only.
            # Height alone does not turn those classes back into rigid objects.
            passable=np.isin(label,cfg.get('passable_object_classes',[13,16,17]))
            bounded_soft &= ~passable
            rigid_low &= ~passable
            candidate &= ~passable
        candidate |= rigid_low | bounded_soft
    if cfg.get('geometry_only'):
        # Image semantics are unavailable; no flexible-class exemption is safe.
        candidate = supported & (hag > cfg['step_m']) & (hag < cfg['car_height_m'])
    if cfg.get('binary_traversability'):
        # OFF-Net's two classes are encoded as 2=free, 4=non-free by the
        # transport adapter. Include non-free ground (e.g. impassable terrain),
        # not just elevated objects. Unknown remains the normal unknown cost.
        candidate = supported & (hag >= -.15) & (hag < cfg['car_height_m']) & (label == 4)
    materials=None
    if cfg.get('layered_materials'):
        from .navigation_materials import material_masks
        materials=material_masks(label,hag,supported,cfg,probability_groups)
        candidate=materials['hard']
    qualified=materials is not None and 'material_hard' in materials
    if qualified:
        hard,counts,maximum=_qualified_geometry(xyz,ij,hag,materials['geometry_candidate'],shape,cfg,surface_ids)
        hard |= materials['material_hard']
        confirmed=np.zeros(shape,bool);confirmed[tuple(ij[hard].T)]=True
        uncertain_points=materials['uncertain'] & ~hard
        uncertain=np.zeros(shape,bool);uncertain[tuple(ij[uncertain_points].T)]=True
        slow=np.zeros(shape,bool);slow[tuple(ij[materials['slow']&~hard].T)]=True
        low=supported & (hag>=-.15) & (hag<=cfg['step_m'])
        slope=planes['slope'].reshape(shape)
        steep=planes['support'].reshape(shape)&(slope>cfg.get('max_terrain_grade',.7))
        debug={f'terrain_{key}':planes[key].reshape(shape) for key in ['height','slope','residual','support','anchors']}
        material_hard=np.zeros(shape,bool);material_hard[tuple(ij[materials['material_hard']].T)]=True
        debug.update(candidate_count=counts,candidate_max_height=maximum,uncertain_obstacle=uncertain,
                     steep=steep,manual_slow=slow,material_confirmed=material_hard,
                     geometry_confirmed=confirmed&~material_hard)
        return hag,supported,low,hard,debug
    counts = np.zeros(shape, np.uint32)
    maximum = np.zeros(shape, np.float32)
    np.add.at(counts, tuple(ij[candidate].T), 1)
    np.maximum.at(maximum, tuple(ij[candidate].T), hag[candidate])
    # A lone low return remains a visible caution cost. Tall thin obstacles
    # retain their hard status even if only one surface is observed.
    confirmed = (counts >= cfg.get('obstacle_min_surfaces', 2)) | (maximum >= cfg.get('single_surface_hard_m', .5))
    if cfg.get('obstacle_support_cell_m'):
        # Confirmation scale must not shrink when the display/planning grid
        # gets finer: otherwise two nearby low-obstacle points become isolated.
        support_keys=np.floor(xyz[candidate,:2]/cfg['obstacle_support_cell_m']).astype(np.int64)
        _,inverse=np.unique(support_keys,axis=0,return_inverse=True)
        support_counts=np.bincount(inverse)
        support_max=np.zeros(len(support_counts));np.maximum.at(support_max,inverse,hag[candidate])
        accepted=(support_counts>=cfg.get('obstacle_min_surfaces',2)) | (support_max>=cfg.get('single_surface_hard_m',.5))
        hard=np.zeros(len(xyz),bool);hard[candidate]=accepted[inverse]
        confirmed[:]=False;confirmed[tuple(ij[hard].T)]=True
    else:
        hard = candidate & confirmed[tuple(ij.T)]
    if materials is not None:
        # A single local rigid return or task-forbidden material survives. Its
        # evidence may be reviewed later, but density cannot silently erase it.
        hard=candidate.copy()
        confirmed[:]=False;confirmed[tuple(ij[hard].T)]=True
    low = supported & (hag >= -.15) & (hag <= cfg['step_m'])
    slope = planes['slope'].reshape(shape)
    steep = planes['support'].reshape(shape) & (slope > cfg.get('max_terrain_grade', .7))
    debug = {f'terrain_{key}': planes[key].reshape(shape) for key in ['height', 'slope', 'residual', 'support', 'anchors']}
    debug.update(candidate_count=counts, candidate_max_height=maximum,
                 uncertain_obstacle=(counts > 0) & ~confirmed, steep=steep)
    if materials is not None:
        slow=np.zeros(shape,bool);slow[tuple(ij[materials['slow']].T)]=True
        debug['manual_slow']=slow
    if 'ramp_supported' in planes:
        debug['ramp_supported']=planes['ramp_supported'].reshape(shape)
    return hag, supported, low, hard, debug
