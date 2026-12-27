"""Measure a continuous local ramp across a wheelbase using predicted ground returns."""
import numpy as np


def refine_planes(planes, query_xy, ground_xyz, cfg):
    """Replace the terrain reference only on a locally witnessed, smooth incline.

    Each half-metre cell contributes one lowest ground return at its actual XY.
    A 3x3 neighbourhood must span both axes, lie on one plane and include the
    central cell. A step, isolated rock top or unsupported extrapolation gets
    the ordinary terrain estimate. Raised returns still go through contact checks.
    """
    planes['ramp_supported'] = np.zeros(len(query_xy),bool)
    cell = cfg.get('terrain_cell_m', .5)
    points = np.asarray(ground_xyz)
    if len(points) < 6:
        return
    ij = np.floor(points[:,:2]/cell).astype(np.int64)
    origin = ij.min(axis=0)
    ij -= origin
    shape = tuple(ij.max(axis=0)+1)
    if min(shape)<3:
        return
    ids = np.ravel_multi_index(ij.T,shape)
    h = -points[:,2]
    low = np.full(np.prod(shape),np.inf)
    np.minimum.at(low, ids, h)
    rows = np.flatnonzero(h==low[ids])
    first = np.full(len(low),len(points))
    np.minimum.at(first,ids[rows],rows)
    known = (first<len(points)).reshape(shape)
    coords = np.pad(points[np.minimum(first,len(points)-1)].reshape(*shape,3),((1,1),(1,1),(0,0)))
    valid = np.pad(known,1)
    dx,dy = np.nonzero(known)
    ix,iy = dx+1,dy+1
    ox,oy = np.indices((3,3)).reshape(2,-1)-1
    sample = coords[ix[:,None]+ox,iy[:,None]+oy]
    mask = valid[ix[:,None]+ox,iy[:,None]+oy]
    covered = (mask.sum(1)>=6) & mask[:,0:3].any(1) & mask[:,6:].any(1)
    covered &= mask[:,[0,3,6]].any(1) & mask[:,[2,5,8]].any(1)
    if not np.any(covered):
        return
    dx,dy,sample,mask = dx[covered],dy[covered],sample[covered],mask[covered]
    centre = (np.column_stack((dx,dy))+origin+.5)*cell
    design = np.ones(sample.shape)
    design[:,:,:2] = sample[:,:,:2]-centre[:,None,:]
    weighted = design*mask[:,:,None]
    gram = weighted.transpose(0,2,1)@design
    rhs = weighted.transpose(0,2,1)@(-sample[:,:,2,None])
    coeff = np.linalg.solve(gram+np.eye(3)*1e-9,rhs)[:,:,0]
    errors = (np.einsum('nki,ni->nk',design,coeff)+sample[:,:,2])*mask
    grade = np.linalg.norm(coeff[:,:2],axis=1)
    valid_fit = (np.abs(errors).max(1)<=.06) & (grade>=.06) & (grade<=cfg.get('max_terrain_grade',.7))
    # Measured support must cover the query. Avoid extrapolating at the edge
    # of the observed region, or over a sharp discontinuity.
    lookup = np.full(shape,-1)
    lookup[dx[valid_fit],dy[valid_fit]]=np.flatnonzero(valid_fit)
    q = np.floor(query_xy/cell).astype(np.int64)-origin
    select = np.flatnonzero((q>=0).all(1) & (q<shape).all(1))
    ref = lookup[tuple(q[select].T)]
    select,ref = select[ref>=0],ref[ref>=0]
    if not len(select):
        return
    at_query = coeff[ref].copy()
    at_query[:,2] += np.sum(at_query[:,:2]*(query_xy[select]-centre[ref]),axis=1)
    planes['ramp_supported'][select]=True
    planes['height'][select]=at_query[:,2]
    planes['coefficients'][select]=at_query
    planes['slope'][select]=grade[ref]
    planes['support'][select]=True
    planes['residual'][select]=np.sqrt((errors[ref]**2).sum(1)/mask[ref].sum(1))
    planes['anchors'][select]=mask[ref].sum(1)

def classify_ramp_edges(grid, snapshot, ramp, cfg):
    """Keep thin, low brush at a verified ground surface as a finite caution cost."""
    from scipy.ndimage import maximum_filter
    hard = grid.hard_counts
    # Keep every other hard class, including rocks, deadwood, trunks and fences.
    surface_votes = hard[1]+hard[3]+hard[12]+hard[15]
    rigid = (hard.sum(axis=0)>surface_votes) | grid.stages['steep']
    height = grid.stages['candidate_max_height']
    core = rigid | (grid.blocked & ((height>.38) | (grid.stages['candidate_count']>=5)))
    edge = (grid.blocked & ramp & grid.observed_ground & (surface_votes>0) &
            (height<=.38) & ~maximum_filter(core,size=3))
    # A thin layer of predicted brush above a well-sampled incline can
    # overhang bare ground. Require actual ground-class returns below it,
    # inspect all observed points for a connection to the chassis, and keep
    # the full hard radius around any neighbouring rigid or upright section.
    xyz = snapshot['points_world']
    labels = snapshot.get('label')
    if labels is None:
        labels = snapshot['probability'].argmax(axis=1)
    indices = grid.indices(xyz[:,:2])
    inside = grid.inside(indices)
    ij = tuple(indices[inside].T)
    elevation = -xyz[inside,2]-grid.stages['terrain_height'][ij]
    surface = np.isin(labels[inside],[1,3,15]) & (np.abs(elevation)<.09)
    supports = np.zeros(grid.cost.shape,np.uint16)
    np.add.at(supports, tuple(indices[inside][surface].T), 1)
    # A layer must fit within 12 cm vertically and start above the wheel.
    body = (elevation>.12) & (elevation<cfg['car_height_m'])
    low = np.full(grid.cost.shape,np.inf)
    np.minimum.at(low,tuple(indices[inside][body].T),elevation[body])
    vertical = (height-low)>.12
    pole = rigid | (grid.blocked & vertical)
    incline = grid.stages['terrain_slope']
    under_brush = (grid.blocked & (hard[12]>0) & (supports>=2) & grid.stages['terrain_support'] &
                   (incline>=.06) & (incline<=cfg.get('max_terrain_grade',.7)) &
                   (grid.stages['terrain_residual']<=.055) & (grid.stages['terrain_anchors']>=8) &
                   (low>.32) & (height<=.85) & ~maximum_filter(pole,size=3))
    edge |= under_brush
    observation = snapshot.get('ramp_observation')
    if observation is not None:
        # Recheck elevated, non-rigid map returns against the latest native
        # beams. Each remaining return in a cell can veto reopening it.
        verify_body = cfg.get('ramp_verify_body_rays',False)
        cells = grid.blocked & grid.stages['terrain_support'] & grid.observed_ground
        if not verify_body:
            cells &= ~rigid
        cells &= (incline>=.06) & (incline<=cfg.get('max_terrain_grade',.7))
        indices_body = indices[inside][body]
        choose = cells[tuple(indices_body.T)]
        rows = np.flatnonzero(inside)[body][choose]
        if len(rows):
            from .navigation_evidence import RayEvidence
            rays = RayEvidence(observation,dict(ray_range_margin_m=.28,ray_radius_m=.055,ray_angle_rad=.006))
            state = rays.classify(xyz[rows])
            rc = tuple(indices[rows].T)
            witnessed = np.zeros(grid.cost.shape,bool)
            retained = np.zeros_like(witnessed)
            witnessed[rc]=True
            retained[tuple(indices[rows[state!=3]].T)]=True
            edge |= witnessed & ~retained & ~maximum_filter(rigid,size=3)
            if verify_body:
                # A former rigid-class return can also be stale. Require the
                # new beams to pass every mapped return in the chassis band
                # AND multiple heights through the column. Any matching
                # surface, obstruction or steep terrain keeps it blocked.
                cleared = witnessed & ~retained & ~grid.stages['steep']
                col = np.argwhere(cleared)
                if len(col):
                    at = tuple(col.T)
                    xy = grid.origin+(col+.5)*grid.cell
                    levels = np.arange(.2,cfg['car_height_m']-.05,.2)
                    offsets = np.array([[0.,0.],[.25,0.],[-.25,0.],[0.,.25],[0.,-.25]])
                    section = np.empty((len(col),len(offsets),len(levels),3))
                    section[:,:,:,:2] = xy[:,None,None]+offsets[None,:,None]
                    section[:,:,:,2] = -(grid.stages['terrain_height'][at][:,None,None]+levels)
                    sampled = rays.classify(section.reshape(-1,3)).reshape(section.shape[:-1])
                    open_section = ((sampled==3).sum(2)>=3).all(1) & ~(np.isin(sampled,[1,2])).any(axis=(1,2))
                    edge[tuple(col[open_section].T)]=True
    grid.blocked[edge]=False
    grid.cost[edge]=np.maximum(grid.cost[edge],6.)
    grid.stages['ramp_edge_caution']=edge
