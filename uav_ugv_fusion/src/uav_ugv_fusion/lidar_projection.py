"""Project native LiDAR update chunks into the same-state render camera."""
import numpy as np
from .geometry import project, transform_points, rigid_transform
from .recording import snapshot_camera
from .scene_labels import quaternion_matrix


def pose_matrix_ned(pose):
    p=np.asarray(pose,dtype=float)
    if p.shape!=(7,) or not np.isfinite(p).all() or not .99<=np.linalg.norm(p[3:])<=1.01:
        raise ValueError('Invalid native NED pose')
    x,y,z,w=p[3:]
    t=np.eye(4)
    t[:3,:3]=quaternion_matrix(dict(x_val=x,y_val=y,z_val=z,w_val=w))
    t[:3,3]=p[:3]
    return rigid_transform(t)


def ue_body_world_ned(camera):
    q=camera['vehicle_quaternion_xyzw']
    x,y,z,w=q
    r=quaternion_matrix(dict(x_val=x,y_val=y,z_val=z,w_val=w))
    flip=np.diag([1.,1.,-1.])
    t=np.eye(4)
    t[:3,:3]=flip@r@flip
    t[:3,3]=flip@np.asarray(camera['vehicle_position_cm'],float)/100
    return rigid_transform(t)


def compensate_scan(observation, camera, origin_ue_cm, *, use_capture_pose=True):
    """Return camera-optical points in column/ray order and provenance IDs.

    Each update's rays share its actual native body pose; no angular point times
    are invented. The naive comparator uses image-time body GT for every ray.
    """
    lidar,meta=observation['lidar'],observation['lidar_acquisition']
    channels,columns=meta['channels'],meta['columns_per_sweep']
    xyz=np.asarray(lidar['point_cloud'],dtype=float).reshape(columns,channels,3)
    origin=np.asarray(origin_ue_cm,dtype=float)/100*np.array([1,1,-1])
    if origin.shape!=(3,) or not np.isfinite(origin).all():
        raise ValueError('Invalid common world origin')
    t_world_camera,k=snapshot_camera(camera)
    t_camera_world=np.linalg.inv(t_world_camera)
    image_body=ue_body_world_ned(camera)
    points=[];indices=[];chunk_ids=[]
    for chunk_id,chunk in enumerate(meta['chunks']):
        body=pose_matrix_ned(chunk['body_pose_local_ned_gt']) if use_capture_pose else image_body.copy()
        if use_capture_pose:body[:3,3]+=origin
        mount=pose_matrix_ned(chunk['sensor_mount_pose'])
        selected=np.asarray(chunk['columns'],int)
        rays=xyz[selected].reshape(-1,3)
        ray_index=(selected[:,None]*channels+np.arange(channels)[None,:]).ravel()
        valid=np.isfinite(rays).all(1)&(np.linalg.norm(rays,axis=1)>1e-8)
        points.append(transform_points(rays[valid],t_camera_world@body@mount))
        indices.append(ray_index[valid])
        chunk_ids.append(np.full(valid.sum(),chunk_id,int))
    if not points:
        return dict(points_camera=np.empty((0,3)),ray_index=np.empty(0,dtype=int),
                    chunk_index=np.empty(0,dtype=int),k=k)
    return dict(points_camera=np.concatenate(points),ray_index=np.concatenate(indices),
                chunk_index=np.concatenate(chunk_ids),k=k)


def depth_residuals(points_camera, k, depth_planar_m, *, absolute_tolerance_m=.2, relative_tolerance=.01):
    depth=np.asarray(depth_planar_m,float)
    uv,front=project(points_camera,k)
    h,w=depth.shape
    inside=front & (uv[:,0]>=0) & (uv[:,0]<=w-1) & (uv[:,1]>=0) & (uv[:,1]<=h-1)
    ids=np.flatnonzero(inside)
    pix=np.rint(uv[ids]).astype(int)
    pix[:,0]=np.clip(pix[:,0],0,w-1);pix[:,1]=np.clip(pix[:,1],0,h-1)
    observed=depth[pix[:,1],pix[:,0]]
    valid=np.isfinite(observed)&(observed>0)&(observed<650)
    difference=points_camera[ids,2]-observed
    tol=absolute_tolerance_m+relative_tolerance*observed
    matched=valid&(np.abs(difference)<=tol)
    residual=np.full(len(points_camera),np.nan)
    valid_mask=np.zeros(len(points_camera),bool)
    matched_mask=np.zeros(len(points_camera),bool)
    residual[ids[valid]]=difference[valid]
    valid_mask[ids[valid]]=True
    matched_mask[ids[matched]]=True
    return dict(total=len(points_camera),in_front=int(front.sum()),inside=int(inside.sum()),
        depth_valid=int(valid.sum()),matched=int(matched.sum()),
        behind_render=int((valid&(difference>tol)).sum()),
        ahead_of_render=int((valid&(difference<-tol)).sum()),
        residual_m=difference[valid],residual_by_ray_m=residual,valid_mask=valid_mask,
        matched_mask=matched_mask,uv=uv,inside_mask=inside)
