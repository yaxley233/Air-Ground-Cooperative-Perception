#!/usr/bin/env python3
"""Explicit spatial-resampling training/association/mapping experiment.

Stages run in separate processes. Labels and world transforms never enter the
semantic or cross-agent transform inference processes. Single-agent capture
poses are used only for sensor preparation and the declared motion prior.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation
from uav_ugv_fusion.recording import sha256_file, snapshot_camera
from uav_ugv_fusion.geometry import project, transform_points

AGENTS = [('Husky1', 'ugv'), ('Drone1', 'uav')]


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def load(path):
    return json.loads(Path(path).read_text())


def read(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def stem(row, source=''):
    return row['session']+'_'+row['frame']+('_'+source if source else '')


def log(stage, index, total, **data):
    print(json.dumps(dict(stage=stage, index=index, total=total, **data)), flush=True)


def guard(c, out, allowed, forbidden):
    allowed = {Path(p).resolve() for p in allowed}
    forbidden = {Path(p).resolve() for p in forbidden}
    roots = [Path(c['raw']).resolve(), out.resolve()]
    opened = set(); denied = []
    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        p = Path(args[0]).resolve()
        if p in forbidden:
            raise PermissionError('Forbidden GT/heldout input: '+str(p))
        if any(p.is_relative_to(r) for r in roots):
            mode = args[1]; flags = args[2]
            writing = isinstance(mode, str) and any(x in mode for x in 'wax+')
            writing |= isinstance(flags, int) and bool(flags & 3)
            if not (writing and p.is_relative_to(out.resolve())) and p not in allowed:
                raise PermissionError('Input outside stage whitelist: '+str(p))
            if p in allowed: opened.add(str(p))
    sys.addaudithook(audit)
    for p in forbidden:
        try:
            with p.open('rb'): raise RuntimeError('Forbidden file readable')
        except PermissionError:
            denied.append(str(p))
    return opened, denied


def initialize(c):
    import torch
    torch.set_num_threads(4); torch.manual_seed(c['seed']); np.random.seed(c['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    return torch


def prepare(c, out):
    import msgpack
    from prepare_spatial_inputs_v2 import load_pair
    from uav_ugv_fusion.spatial_inputs import native_geometry
    from uav_ugv_fusion.lidar_projection import ue_body_world_ned
    from uav_ugv_fusion.task_region import select_task_points, task_mask, coordinates
    from uav_ugv_fusion.models.lidar_encoder import voxel_statistics
    from uav_ugv_fusion.metric_registration import visible_native
    for folder in ['inputs', 'registration_inputs', 'evaluation_geometry']:
        (out/folder).mkdir()
    sources = {}; rows = []; poses = {}; coverage = []; sealed = {}
    def bind(p):
        p = Path(p); digest=sha256_file(p)
        if str(p.resolve()) in sealed:assert sealed[str(p.resolve())]==digest,'Source seal mismatch: '+str(p)
        sources[str(p.resolve())] = digest
    for p in [c['dataset'], c['dino_weights'], c['roma_weights'], c['rules']]: bind(p)
    dataset = load(c['dataset'])
    assert dataset['split_pairs'] == {'train': 503, 'validation': 233, 'test': 288}
    for session in dataset['sessions']:
        folder = Path(session['path'])
        assert sha256_file(folder/'manifest.json') == session['manifest_sha256']
        sealed.update({str((folder/f['path']).resolve()):f['sha256'] for f in load(folder/'manifest.json')['files']})
        bind(folder/'manifest.json'); bind(folder/'source_mapping.json')
    for i, row in enumerate(c['rows']):
        folder = Path(c['raw'])/row['session']
        packet, calib, cams, body, paths = load_pair(folder, row['frame'])
        assert packet['world_paused'] and packet['Husky1']['lidar_acquisition']['paused_trajectory_snapshot']
        for p in paths: bind(p)
        bg = ue_body_world_ned(cams['Husky1']); pose_entry = {}
        for ag, source in AGENTS:
            cam = cams[ag]; obs = packet[ag]
            assert obs['lidar_acquisition']['surface_backend'].startswith('raster')
            geo = native_geometry(obs, cam, calib['local_ned_origins_ue_cm'][ag], body, width=752, height=480)
            tc, k = snapshot_camera(cam); tb = ue_body_world_ned(cam)
            world = transform_points(geo['points_camera'], tc)
            radial = np.linalg.norm(geo['points_sensor_m'], axis=1) <= c['range_m']+1e-5
            p = c['policy']; ext = {k: p[k] for k in ['front_m', 'rear_m', 'radius_m', 'vertical_m']}
            idx = np.flatnonzero(radial)
            chosen = idx[select_task_points(world[idx], body, bg[:3, :3], stem(row,source),
                budget=p['point_budget'], seed=c['seed'], voxel_m=.5, **ext)]
            assert len(chosen) == p['point_budget'] and len(np.unique(geo['ray_index'][chosen])) == len(chosen)
            assert task_mask(world[chosen], body, bg[:3, :3], **ext).all()
            rgb_path = folder/'render'/row['frame']/(ag+'_rgb.png'); bind(rgb_path)
            labels_path = folder/'labels'/row['frame']/(ag+'.npz'); bind(labels_path)
            with Image.open(rgb_path) as im:
                assert im.size == (1504,960)
                rgb = np.asarray(im.convert('RGB').resize((752,480),Image.Resampling.BILINEAR))
            a = {k: geo[k][chosen] for k in ['points_sensor_m','uv','rgb_visible','geometric_quality','ray_index']}
            a.update(rgb=rgb, points_camera=geo['points_camera'][chosen].astype(np.float32),
                points_body=transform_points(geo['points_camera'][chosen],np.linalg.inv(tb)@tc),
                statistics=voxel_statistics(a['points_sensor_m']), t_body_camera=np.linalg.inv(tb)@tc,
                k=k, image_size=np.array([1504,960]))
            path = out/'inputs'/(stem(row,source)+'.npz'); np.savez_compressed(path,**a)
            valid_idx = np.flatnonzero(radial)
            reg, cnt = visible_native(geo['points_camera'][valid_idx],geo['ray_index'][valid_idx],
                geo['chunk_index'][valid_idx],np.zeros(len(valid_idx)),k,np.array([1504,960]),c['registration'])
            reg['t_body_camera'] = np.linalg.inv(tb)@tc
            rp = out/'registration_inputs'/(stem(row,source)+'.npz'); np.savez_compressed(rp,**reg)
            ep = out/'evaluation_geometry'/(stem(row,source)+'.npz')
            # Evaluation reference uses ALL measured ROI returns, independent of budget selection.
            all_ids = np.flatnonzero(radial & task_mask(world,body,bg[:3,:3],**ext))
            np.savez_compressed(ep, points_camera=geo['points_camera'][all_ids],
                points_world=world[all_ids], ray_index=geo['ray_index'][all_ids], k=k)
            pose_entry[source] = dict(body=tb.tolist(), camera=tc.tolist())
            local = coordinates(world[chosen],body,bg[:3,:3])
            distances = np.linalg.norm(a['points_sensor_m'],axis=1)
            cov = dict(pair_id=row['pair_id'],source=source,points=len(chosen),
                native_roi_points=len(all_ids),covered_columns=geo['covered_columns'],
                front_max_m=float(local[:,0].max()),range_max_m=float(distances.max()),
                height_above_body_max_m=float(-local[:,2].min()),
                bins=[int(((distances>=lo)&(distances<hi)).sum()) for lo,hi in [(0,10),(10,30),(30,60.00001)]],
                above_old_5m_crop=int((np.abs(local[:,2])>5).sum()),registration_counts=cnt)
            coverage.append(cov)
            rows.append(dict(row,source=source,agent=ag,input=str(path.resolve()),input_sha256=sha256_file(path),
                registration_input=str(rp.resolve()),evaluation_geometry=str(ep.resolve()),rgb=str(rgb_path.resolve()),
                labels=str(labels_path.resolve())))
        poses[row['pair_id']] = pose_entry
        if (i+1)%25 == 0: log('prepare',i+1,len(c['rows']))
    save(out/'prepared.json',dict(rows=rows)); save(out/'evaluation_poses.json',poses)
    save(out/'source_sha256.json',sources); save(out/'coverage.json',coverage)
    import torch, scipy, PIL
    save(out/'environment.json',dict(python=sys.version,platform=platform.platform(),gpu=torch.cuda.get_device_name(0),
        versions=dict(torch=torch.__version__,numpy=np.__version__,scipy=scipy.__version__,PIL=PIL.__version__),
        dataset_sha256=sha256_file(c['dataset']),snapshot_timing='original frame order; original_world_seconds as replay clock'))


def targets(c, out):
    from uav_ugv_fusion.lidar_projection import depth_residuals
    (out/'targets').mkdir(); manifest = load(out/'prepared.json'); references = {}
    for i,row in enumerate(manifest['rows']):
        a = read(row['input']); e = read(row['evaluation_geometry']); gt = read(row['labels'])
        labels = np.asarray(gt['semantic_class']); valid = gt['valid_mask'] & (labels>0)
        gt_native = np.where(valid,labels,0).astype(np.uint8)
        def point_truth(pc):
            d = depth_residuals(pc,a['k'],gt['depth_planar_m'])
            uv = np.nan_to_num(d['uv'],nan=-1e9); pix = np.rint(uv).astype(np.int64)
            inside = d['matched_mask']
            result = np.zeros(len(pc),np.uint8); ids = np.flatnonzero(inside)
            result[ids] = gt_native[pix[ids,1],pix[ids,0]]
            return result
        y = point_truth(a['points_camera']); ey = point_truth(e['points_camera'])
        keys, inv = np.unique(np.floor(e['points_world']/.2).astype(np.int64),axis=0,return_inverse=True)
        votes = np.zeros((len(keys),24),np.int32); np.add.at(votes,(inv,ey),1); votes[:,0]=0
        ref_labels = votes.argmax(1).astype(np.uint8)
        # Conflicting nonzero supervision remains ambiguous rather than majority GT.
        ref_labels[(votes>0).sum(1)!=1] = 0
        references.setdefault(row['pair_id'],{})[row['source']] = (keys,ref_labels)
        path = out/'targets'/(stem(row,row['source'])+'.npz')
        np.savez_compressed(path,labels_3d=y,ray_index=a['ray_index'])
        if row['source']=='uav':
            pair = references.pop(row['pair_id']); g,u = pair['ugv'],pair['uav']
            np.savez_compressed(out/'targets'/(stem(row)+'_reference.npz'),
                ugv_keys=g[0],ugv_labels=g[1],uav_keys=u[0],uav_labels=u[1])
        if (i+1)%50 == 0:log('targets',i+1,len(manifest['rows']))


def features(c,out):
    torch = initialize(c)
    assert sha256_file(c['dino_weights']) == c['dino_sha256']
    dino = torch.hub.load(c['dino_repo'],'dinov3_vitb16',source='local',pretrained=False).cuda().eval().requires_grad_(False)
    dino.load_state_dict(torch.load(c['dino_weights'],map_location='cpu',weights_only=True),strict=True)
    rows = load(out/'prepared.json')['rows']; (out/'features').mkdir()
    allowed=[r['input'] for r in rows]
    opened,denied=guard(c,out,allowed,[rows[0]['labels'],out/'evaluation_poses.json'])
    mean=torch.tensor([.485,.456,.406],device='cuda')[None,:,None,None]
    std=torch.tensor([.229,.224,.225],device='cuda')[None,:,None,None]
    start=time.perf_counter()
    for i,row in enumerate(rows):
        a=read(row['input']); assert sha256_file(row['input'])==row['input_sha256']
        rgb=torch.as_tensor(a['rgb'].transpose(2,0,1).copy(),device='cuda').float()[None]/255
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            tokens=dino.forward_features((rgb-mean)/std)['x_norm_patchtokens']
        assert tokens.shape==(1,1410,768) and torch.isfinite(tokens).all()
        grid=tokens.float().transpose(1,2).reshape(768,30,47).cpu().numpy().astype(np.float16)
        np.savez_compressed(out/'features'/(stem(row,row['source'])+'.npz'),patch=grid)
        if (i+1)%50==0:log('features',i+1,len(rows),seconds=time.perf_counter()-start)
    # Reading metadata after guard is prohibited; the loaded manifest is authoritative.
    save(out/'features/access.json',dict(opened=sorted(opened),denied=denied,labels_used=False,
        backbone='dinov3_vitb16',input_hw=[480,752],grid_hw=[30,47],weights_sha256=c['dino_sha256']))


def torch_frame(a,patch):
    import torch
    from torch.nn import functional as F
    from uav_ugv_fusion.models.pillar_semantic import pillar_inputs
    def t(x,dtype=torch.float32):return torch.as_tensor(np.array(x,copy=True),dtype=dtype,device='cuda')
    grid=t(patch)[None]; rgb=t(a['rgb'].transpose(2,0,1))[None]/255
    mean=rgb.new_tensor([.485,.456,.406])[None,:,None,None]
    std=rgb.new_tensor([.229,.224,.225])[None,:,None,None]
    uv=t(a['uv']); coords=(uv+.5)/uv.new_tensor([752,480])*2-1
    coords=torch.nan_to_num(coords,nan=-10000.,posinf=10000.,neginf=-10000.)
    sampled=F.grid_sample(grid,coords.reshape(1,1,-1,2),mode='bilinear',align_corners=False,padding_mode='zeros')
    sampled=F.normalize(sampled[0,:,0].T,dim=1)
    visible=t(a['rgb_visible']);sampled=torch.where(visible[:,None].bool(),sampled,torch.zeros_like(sampled))
    g=a['_grouping'] if '_grouping' in a else pillar_inputs(a['points_sensor_m'],.5)
    grouping={k:t(v,torch.int64 if k in ['order','counts','inverse','flat'] else torch.float32)
        if isinstance(v,np.ndarray) else v for k,v in g.items()}
    args=(t(a['points_sensor_m']),t(a['statistics']),grouping,sampled,visible,t(a['geometric_quality']))
    return grid,(rgb-mean)/std,args


def model_digest(model):
    h=hashlib.sha256()
    for k,v in model.state_dict().items(): h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def train(c,out):
    torch=initialize(c)
    from torch.nn import functional as F
    from uav_ugv_fusion.models.pillar_semantic import MatchedSemanticModel,pillar_inputs
    allrows=load(out/'prepared.json')['rows'];rows=[r for r in allrows if r['split']=='train']
    (out/'heads').mkdir(exist_ok=c.get('_resume',False));records=[]
    feat=lambda r:out/'features'/(stem(r,r['source'])+'.npz')
    target=lambda r:out/'targets'/(stem(r,r['source'])+'.npz')
    allowed=[p for r in rows for p in [r['input'],feat(r),target(r)]]
    allowed += [out/'heads'/(s+'.pt') for s in ['ugv','uav']]
    allowed += [out/'logs/train_initial.log']
    held=next(r for r in allrows if r['split']=='test')
    opened,denied=guard(c,out,allowed,[target(held),held['labels'],out/'evaluation_poses.json'])
    for source in ['ugv','uav']:
        cache=[];counts=np.zeros(24,np.int64)
        for row in rows:
            if row['source']!=source:continue
            a=read(row['input']);patch=read(feat(row))['patch'];y=read(target(row))
            assert np.array_equal(y['ray_index'],a['ray_index'])
            a['_grouping']=pillar_inputs(a['points_sensor_m'],.5)
            cache.append((a,patch,y['labels_3d']));counts+=np.bincount(y['labels_3d'],minlength=24)
        observed=counts.copy();observed[0]=0;present=observed>0;weight=np.zeros(24,np.float32)
        weight[present]=np.minimum(np.sqrt(observed.sum()/observed[present]),20);weight[present]/=weight[present].mean()
        weights=torch.tensor(weight,device='cuda');torch.manual_seed(c['seed'])
        point=MatchedSemanticModel('pillar').cuda();initial=model_digest(point)
        path=out/'heads'/(source+'.pt')
        if path.exists() and c.get('_resume',False):
            ck=torch.load(path,map_location='cpu',weights_only=True)
            assert ck['epoch']==c['epochs'] and ck['seed']==c['seed']
            point.load_state_dict(ck['point'],strict=True);final=model_digest(point);assert final!=initial
            history=[json.loads(line) for line in (out/'logs/train_initial.log').read_text().splitlines() if line.startswith('{')]
            history=[r for r in history if r.get('stage')=='train' and r.get('source')==source]
            assert [r['epoch'] for r in history]==list(range(1,c['epochs']+1))
            assert all(r['updates']==503 and r['valid_points']==int(observed.sum()) for r in history)
            records.append(dict(source=source,frames=len(cache),initial=initial,final=final,class_counts=counts.tolist(),
                class_weights=weight.tolist(),epochs=history,checkpoint=str(path.resolve()),sha256=sha256_file(path),
                resumed_completed_checkpoint=True))
            print(json.dumps(dict(stage='train',source=source,action='recovered_complete_20epoch_checkpoint',sha256=sha256_file(path))),flush=True)
            del cache,point;torch.cuda.empty_cache();continue
        optimizer=torch.optim.AdamW(point.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay'])
        rng=np.random.default_rng(c['seed']);hist=[];start=time.perf_counter()
        for epoch in range(1,c['epochs']+1):
            losses=0.;steps=0;valid_points=0
            for index in rng.permutation(len(cache)):
                a,patch,y=cache[index];_,_,args=torch_frame(a,patch)
                labels=torch.as_tensor(y.astype(np.int64),device='cuda');valid=labels>0
                if not valid.any():raise ValueError('Training frame lacks targets')
                keep=(torch.rand(len(labels),device='cuda')>=.5).float()
                logits=point(*args[:4],args[4]*keep,args[5])
                loss=F.cross_entropy(logits[valid],labels[valid],weight=weights)
                assert torch.isfinite(loss),'Nonfinite loss'
                optimizer.zero_grad(set_to_none=True);loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(point.parameters(),5.);assert torch.isfinite(grad)
                optimizer.step();losses+=float(loss.detach());steps+=1;valid_points+=int(valid.sum())
            record=dict(epoch=epoch,loss=losses/steps,updates=steps,valid_points=valid_points,seconds=time.perf_counter()-start)
            hist.append(record);log('train',epoch,c['epochs'],source=source,**record)
        final=model_digest(point);assert initial!=final
        path=out/'heads'/(source+'.pt')
        torch.save(dict(point={k:v.detach().cpu() for k,v in point.state_dict().items()},epoch=c['epochs'],seed=c['seed']),path)
        records.append(dict(source=source,frames=len(cache),initial=initial,final=final,class_counts=counts.tolist(),
            class_weights=weight.tolist(),epochs=hist,checkpoint=str(path.resolve()),sha256=sha256_file(path)))
        del cache,point,optimizer;torch.cuda.empty_cache()
    save(out/'heads/training.json',dict(models=records,train_pairs=503,fixed_final_epoch=True))
    save(out/'heads/access.json',dict(opened=sorted(opened),denied=denied,heldout_labels_used=False))


def predict(c,out):
    torch=initialize(c)
    from uav_ugv_fusion.models.pillar_semantic import MatchedSemanticModel
    rows=load(out/'prepared.json')['rows'];models={}
    for source in ['ugv','uav']:
        ck=torch.load(out/'heads'/(source+'.pt'),map_location='cpu',weights_only=True)
        point=MatchedSemanticModel('pillar').cuda().eval();point.load_state_dict(ck['point'],strict=True);models[source]=point
    (out/'predictions').mkdir()
    allowed=[p for r in rows for p in [r['input'],out/'features'/(stem(r,r['source'])+'.npz')]]
    opened,denied=guard(c,out,allowed,[rows[0]['labels'],out/'targets'/(stem(rows[0],'ugv')+'.npz'),out/'evaluation_poses.json'])
    counts=[];start=time.perf_counter()
    for i,row in enumerate(rows):
        a=read(row['input']);patch=read(out/'features'/(stem(row,row['source'])+'.npz'))['patch']
        _,_,args=torch_frame(a,patch);point=models[row['source']]
        with torch.inference_mode():
            fused=point(*args).softmax(1)
            lidar=point(*args[:4],torch.zeros_like(args[4]),args[5]).softmax(1)
        for prob in [fused,lidar]:assert torch.isfinite(prob).all() and torch.allclose(prob.sum(1),torch.ones(len(prob),device='cuda'),atol=1e-5)
        np.savez_compressed(out/'predictions'/(stem(row,row['source'])+'.npz'),probability=fused.cpu().numpy().astype(np.float32),
            lidar_only=lidar.cpu().numpy().astype(np.float32),ray_index=a['ray_index'])
        counts.append(dict(pair_id=row['pair_id'],source=row['source'],points=len(fused)))
        if (i+1)%50==0:log('predict',i+1,len(rows),seconds=time.perf_counter()-start)
    save(out/'predictions/access.json',dict(opened=sorted(opened),denied=denied,labels_used=False,GT_pose_read=False))
    save(out/'predictions/counts.json',counts)


def objects(a,p):
    from scipy.sparse.csgraph import connected_components
    labels=p['probability'].argmax(1);ids=np.zeros(len(labels),np.int32);objects=[];next_id=1
    for cls in [4,5,6,7,12,13,14,17,18,20,22,23]:
        chosen=np.flatnonzero(labels==cls)
        if len(chosen)<12:continue
        xyz=a['points_body'][chosen];tree=cKDTree(xyz)
        graph=tree.sparse_distance_matrix(tree,.6,output_type='coo_matrix')
        count,group=connected_components(graph,directed=False)
        counts=np.bincount(group,minlength=count)
        for g in np.flatnonzero(counts>=12):
            idx=chosen[group==g];ids[idx]=next_id;points=a['points_body'][idx]
            objects.append(dict(id=next_id,semantic_class=cls,points=len(idx),
                centre_body_m=points.mean(0).tolist(),min_body_m=points.min(0).tolist(),max_body_m=points.max(0).tolist(),
                ray_index=a['ray_index'][idx].tolist()))
            next_id+=1
    return ids,objects


def associations(ga,gp,ua,up,matches):
    from scipy.optimize import linear_sum_assignment
    gids,go=objects(ga,gp);uids,uo=objects(ua,up)
    def region(a,labels,uv):
        ids=np.flatnonzero(a['rgb_visible']);result=np.zeros(len(uv),int)
        if not len(ids):return result
        distances,near=cKDTree((a['uv'][ids]+.5)*2-.5).query(uv,distance_upper_bound=8.)
        valid=np.isfinite(distances);result[valid]=labels[ids[near[valid]]]
        return result
    gr=region(ga,gids,matches['source_uv']);ur=region(ua,uids,matches['target_uv'])
    votes=np.zeros((len(go)+1,len(uo)+1),np.int32);np.add.at(votes,(gr,ur),1);score=votes[1:,1:].astype(float)
    if len(go) and len(uo):
        score*=np.array([[g['semantic_class']==u['semantic_class'] for u in uo] for g in go]);rr,cc=linear_sum_assignment(-score)
    else:rr,cc=[],[]
    pairs=[]
    for r,col in zip(rr,cc):
        v=int(score[r,col]);fraction=v/max(int(votes[r+1,1:].sum()),1)
        if v<3 or fraction<.25:continue
        idx=np.flatnonzero((gr==r+1)&(ur==col+1))
        pairs.append(dict(ugv_region=int(r+1),uav_region=int(col+1),votes=v,source_vote_fraction=fraction,
            semantic_class=go[r]['semantic_class'],match_indices=idx.tolist()))
    return dict(ugv_objects=go,uav_objects=uo,associations=pairs,identity_reference='unavailable',
        object_contract='Prediction point connected components: .6m, minimum12 actual points; not independent instance masks'),gids,uids


def match(c,out):
    import torch
    from romav2 import RoMaV2
    from uav_ugv_fusion.metric_registration import correspondences,estimate_one,sample_field
    torch.set_num_threads(4);torch.manual_seed(c['seed']);torch.set_float32_matmul_precision('highest')
    assert sha256_file(c['roma_weights'])==c['roma_sha256']
    model=RoMaV2();model.apply_setting('precise')
    rows=load(out/'prepared.json')['rows'];by={r['pair_id']+'/'+r['source']:r for r in rows}
    (out/'matches').mkdir();records=[]
    allowed=[p for r in rows for p in [r['input'],r['rgb'],r['registration_input'],out/'predictions'/(stem(r,r['source'])+'.npz')]]
    opened,denied=guard(c,out,allowed,[rows[0]['labels'],out/'evaluation_poses.json'])
    for i,row in enumerate(c['rows']):
        tick=time.perf_counter();gr,ur=[by[row['pair_id']+'/'+s] for s in ['ugv','uav']]
        with torch.inference_mode(): pred=model.match(Path(gr['rgb']),Path(ur['rgb']))
        # Coarse warp storage retains all native source queries used for this run.
        warp={k:pred[k].float().cpu().numpy() for k in ['warp_AB','warp_BA','overlap_AB','overlap_BA']}
        g,u=[read(r['registration_input']) for r in [gr,ur]]
        ab,count=correspondences(g,u,warp,'AB',c['registration'])
        ba,backcount=correspondences(u,g,warp,'BA',c['registration'])
        rec,fit=estimate_one(ab,u['k'],'rigid_ransac',c['registration'])
        if 'candidate_t_target_source' in rec:
            canonical=np.linalg.inv(np.asarray(rec['candidate_t_target_source']))
            rec['candidate_t_ugv_camera_uav_camera']=canonical.tolist()
            rec['candidate_t_ugv_body_uav_body']=(g['t_body_camera']@canonical@np.linalg.inv(u['t_body_camera'])).tolist()
        rec.update(pair_id=row['pair_id'],session=row['session'],frame=row['frame'],split=row['split'],
            support=count,back_support=backcount,seconds=time.perf_counter()-tick)
        assoc,gm,um=associations(read(gr['input']),read(out/'predictions'/(stem(gr,'ugv')+'.npz')),
                                read(ur['input']),read(out/'predictions'/(stem(ur,'uav')+'.npz')),ab)
        save(out/'matches'/(stem(row)+'.json'),dict(registration=rec,objects=assoc))
        arrays={direction+'_'+k:v for direction,m in [('AB',ab),('BA',ba)] for k,v in m.items()}
        arrays.update({'fit_'+k:v for k,v in fit.items()});arrays.update(ugv_point_region=gm,uav_point_region=um)
        for direction,own,other in [('AB',g,u),('BA',u,g)]:
            ids=own['sample_index'];source_uv=own['uv'][ids]
            arrays[direction+'_query_xyz']=own['points_camera'][ids]
            arrays[direction+'_query_target_uv']=(sample_field(warp['warp_'+direction],source_uv,own['image_size'])+1)*other['image_size']/2-.5
            arrays[direction+'_query_overlap']=sample_field(warp['overlap_'+direction],source_uv,own['image_size'])[:,0]

        np.savez_compressed(out/'matches'/(stem(row)+'.npz'),**arrays)
        records.append(rec);del pred,warp
        if (i+1)%25==0:log('match',i+1,len(c['rows']))
    save(out/'matches/registrations.json',records)
    save(out/'matches/access.json',dict(opened=sorted(opened),denied=denied,GT_pose_read=False,labels_used=False))


def packed(keys):
    k=np.asarray(keys,np.int64);assert np.all(np.abs(k)<1048576)
    return ((k[:,0]+1048576)*2097152+(k[:,1]+1048576))*2097152+(k[:,2]+1048576)


def cm(y,p,mask=None):
    y=np.asarray(y);p=np.asarray(p)
    if mask is None:mask=y>0
    return np.bincount(y[mask].astype(np.int64)*24+p[mask].astype(np.int64),minlength=576).reshape(24,24)


def summary(matrix):
    m=np.asarray(matrix);total=int(m.sum());correct=int(np.trace(m));den=m.sum(0)+m.sum(1)-np.diag(m)
    iou=np.divide(np.diag(m),den,out=np.zeros(24,float),where=den>0)
    present=m.sum(1)>0;present[0]=False
    return dict(total=total,correct=correct,wrong=int(total-correct-m[:,0].sum()),unknown=int(m[:,0].sum()),
        accuracy=correct/total if total else None,macro_iou=float(iou[present].mean()) if present.any() else None,
        per_class=[dict(id=i,total=int(m[i].sum()),correct=int(m[i,i]),predicted=int(m[:,i].sum()),iou=float(iou[i])) for i in range(24)],
        confusion=m.tolist())


def lookup(keys,reference,values):
    code=packed(keys);query=packed(reference);index=np.searchsorted(code,query);found=index<len(code)
    found[found]&=code[index[found]]==query[found]
    result=np.zeros(len(query),np.uint8);result[found]=values[index[found]]
    return result,found


def batch_equivalence(c,out,by,poses):
    from uav_ugv_fusion.surface_batch import BatchSurfaceReceiver
    from uav_ugv_fusion.causal_surface_replay import CausalSurfaceReceiver,SurfacePacket
    fast=BatchSurfaceReceiver(c['surface_library'])
    original=CausalSurfaceReceiver(calibration_version='resampled-v11',model_version='dino-20',map_epoch='equivalence',
        frame_id='world_ned',method='average',max_cells=1000000)
    selected=c['rows'][:3];lookup={};max_xyz=0.;max_prob=0.;events=[]
    for i,row in enumerate(selected):
        for j,source in enumerate(['ugv','uav']):
            r=by[row['pair_id']+'/'+source];a=read(r['input']);p=read(out/'predictions'/(stem(row,source)+'.npz'))
            pose=np.asarray(poses[row['pair_id']][source]['body']);identity=str(i)+'/'+source;lookup[identity]=i
            xyz=a['points_body'][:512];prob=p['probability'][:512];stamp=row['time']
            packet=SurfacePacket(source,identity,stamp,xyz,prob,pose,'resampled-v11','dino-20','equivalence','world_ned',True)
            oe=original.ingest(packet,stamp);fe=fast.ingest(transform_points(xyz,pose),prob,j,i,stamp)
            assert Counter(oe['point_actions'])==Counter(fe['point_actions']),(oe,fe)
            original_snapshot=original.snapshot(stamp,lookup);batch=fast.snapshot(stamp)
            assert np.array_equal(original_snapshot['source_ids'],batch['source_ids'])
            assert np.allclose(original_snapshot['source_times'],batch['source_times'],atol=0,rtol=0,equal_nan=True)
            dx=float(np.max(np.abs(original_snapshot['points_world']-batch['points_world']),initial=0))
            dp=float(np.max(np.abs(original_snapshot['probability']-batch['probability']),initial=0))
            assert dx==0 and dp<1e-12,(dx,dp)
            max_xyz=max(max_xyz,dx);max_prob=max(max_prob,dp)
            duplicate_original=original.ingest(packet,stamp);duplicate_fast=fast.ingest(transform_points(xyz,pose),prob,j,i,stamp)
            assert duplicate_original['action']==duplicate_fast['action']=='duplicate'
            assert duplicate_original['writes']==duplicate_fast['writes']==0
            events.append(dict(frame=row['frame'],source=source,points=len(xyz),geometry_max_m=dx,probability_max=dp))
    now=selected[-1]['time']+30.001
    assert len(original.snapshot(now,lookup)['points_world'])==len(fast.snapshot(now)['points_world'])==0
    # Future and stale packets exercise real sensor geometry with the original admission order.
    future=SurfacePacket('ugv','future',now+1,xyz,prob,pose,'resampled-v11','dino-20','equivalence','world_ned',True)
    assert original.ingest(future,now)['action']==fast.ingest(transform_points(xyz,pose),prob,0,1000,now+1,now)['action']=='future'
    stale=SurfacePacket('ugv','stale',now-31,xyz,prob,pose,'resampled-v11','dino-20','equivalence','world_ned',True)
    assert original.ingest(stale,now)['action']==fast.ingest(transform_points(xyz,pose),prob,0,1001,now-31,now)['action']=='stale'
    save(out/'maps/batch_equivalence.json',dict(passed=True,actual_frames=3,points_per_packet=512,events=events,
        geometry_max_m=max_xyz,probability_max=max_prob,duplicate_zero_write=True,future_zero_write=True,stale_zero_write=True,ttl_empty=True,
        limits='Average, no normals, fixed valid versions; full extended version/identity-collision suite not newly executed'))


def map_align(snap,reference):
    keys,inv,n=np.unique(snap['keys'],axis=0,return_inverse=True,return_counts=True)
    prob=np.zeros((len(keys),24));np.add.at(prob,inv,snap['probability']);prob/=n[:,None]
    return lookup(keys,reference,prob.argmax(1))


def mapping(c,out):
    from uav_ugv_fusion.surface_batch import BatchSurfaceReceiver
    rows=load(out/'prepared.json')['rows'];by={r['pair_id']+'/'+r['source']:r for r in rows}
    poses=load(out/'evaluation_poses.json');reg={r['pair_id']:r for r in load(out/'matches/registrations.json')}
    (out/'maps').mkdir();reports=[];finals=[];batch_equivalence(c,out,by,poses)
    for session in c['sessions']:
        selected=[r for r in c['rows'] if r['session']==session]
        maps={k:BatchSurfaceReceiver(c['surface_library']) for k in ['ugv','gt','estimated','same_available_gt']}
        logrows=[];geometry_errors=[];cms={mode:{s:np.zeros((24,24),np.int64) for s in ['all','B']} for mode in maps}
        for i,row in enumerate(selected):
            now=row['time'];pose=poses[row['pair_id']];bg=np.asarray(pose['ugv']['body']);bu=np.asarray(pose['uav']['body'])
            r=reg[row['pair_id']];accepted=r['accepted'];estimated=np.asarray(r['candidate_t_ugv_body_uav_body']) if accepted else None
            for j,source in enumerate(['ugv','uav']):
                item=by[row['pair_id']+'/'+source];a=read(item['input']);p=read(out/'predictions'/(stem(row,source)+'.npz'))
                assert np.array_equal(a['ray_index'],p['ray_index'])
                gp=bg if j==0 else bu;ep=bg if j==0 else bg@estimated if accepted else None
                for mode in maps:
                    registered=j==0 or mode=='gt' or accepted
                    if mode=='ugv' and j==1:registered=False
                    placement=gp if mode in ['gt','same_available_gt','ugv'] else ep
                    # A rejected packet has its real body geometry but cannot write.
                    points=transform_points(a['points_body'],placement) if registered else a['points_body']
                    event=maps[mode].ingest(points,p['probability'],j,i,now,registered=registered)
                    logrows.append(dict(frame=row['frame'],source=source,mode=mode,registered=bool(registered),time=now,**event))
                if j==1 and accepted:
                    error=np.linalg.norm(transform_points(a['points_body'],gp)-transform_points(a['points_body'],ep),axis=1)
                    geometry_errors.append(dict(frame=row['frame'],points=len(error),over_0_1m=int((error>.1).sum()),
                        median_m=float(np.median(error)),p95_m=float(np.quantile(error,.95)),max_m=float(error.max())))
            ref=read(out/'targets'/(stem(row)+'_reference.npz'))
            rk,inv=np.unique(np.r_[ref['ugv_keys'],ref['uav_keys']],axis=0,return_inverse=True)
            gv=np.zeros(len(rk),bool);uv=np.zeros(len(rk),bool);votes=np.zeros((len(rk),24),np.int32);offset=0
            for source in ['ugv','uav']:
                yy=ref[source+'_labels'];idx=inv[offset:offset+len(yy)];offset+=len(yy);np.add.at(votes,(idx,yy),1)
                if source=='ugv':gv[idx]=True
                else:uv[idx]=yy>0
            votes[:,0]=0;truth=votes.argmax(1).astype(np.uint8);truth[(votes>0).sum(1)!=1]=0;b=(truth>0)&uv&~gv
            pairscore=dict(pair_id=row['pair_id'],split=row['split'],reference_labeled=int((truth>0).sum()),B=int(b.sum()),maps={})
            for mode,m in maps.items():
                snap=m.snapshot(now);prediction,found=map_align(snap,rk);vals={}
                assert np.all(snap['source_times'][snap['active_sources']]<=now)
                for subset,mask in [('all',truth>0),('B',b)]:
                    matrix=cm(truth,prediction,mask);cms[mode][subset]+=matrix;vals[subset]={k:v for k,v in summary(matrix).items() if k not in ['confusion','per_class']}
                pairscore['maps'][mode]=vals
            reports.append(pairscore)
            if (i+1)%25==0:log('mapping',i+1,len(selected),session=session)
        finaltime=selected[-1]['time'];manifest={}
        for mode,m in maps.items():
            snap=m.snapshot(finaltime);path=out/'maps'/(session+'_'+mode+'.npz');np.savez_compressed(path,**snap)
            assert len(m.snapshot(finaltime+30.001)['points_world'])==0
            manifest[mode]=dict(path=str(path.resolve()),surfaces=len(snap['points_world']),peak_surfaces=int(snap['peak_surfaces']),
                sha256=sha256_file(path),scores={s:summary(v) for s,v in cms[mode].items()})
        save(out/'maps'/(session+'_events.json'),logrows);save(out/'maps'/(session+'_point_placement.json'),geometry_errors)
        finals.append(dict(session=session,split=selected[0]['split'],frames=len(selected),maps=manifest))
    save(out/'maps/per_pair.json',reports);save(out/'maps/manifest.json',finals)


def score(c,out):
    from uav_ugv_fusion.lidar_projection import depth_residuals
    from scipy.spatial.transform import Rotation
    rows=load(out/'prepared.json')['rows'];poses=load(out/'evaluation_poses.json')
    matrices={};details=[];camera_coverage=[];pixel_matches=[];pose_rows=[];object_rows=[];calibration={}
    def add(split,source,subset,m):
        key=split+'/'+source+'/'+subset
        if key not in matrices:matrices[key]=np.zeros((24,24),np.int64)
        matrices[key]+=m
    for i,row in enumerate(rows):
        a=read(row['input']);p=read(out/'predictions'/(stem(row,row['source'])+'.npz'))
        target=read(out/'targets'/(stem(row,row['source'])+'.npz'));gt=read(row['labels'])
        y=target['labels_3d'];vis=a['rgb_visible'];rng=np.linalg.norm(a['points_sensor_m'],axis=1)
        entry=dict(pair_id=row['pair_id'],source=row['source'],split=row['split'],points={})
        for mode in ['probability','lidar_only']:
            for subset,mask in [('all',y>0),('rgb_visible',(y>0)&vis),('rgb_invisible',(y>0)&~vis),
                                ('0_10m',(y>0)&(rng<=10)),('10_30m',(y>0)&(rng>10)&(rng<=30)),('30_60m',(y>0)&(rng>30)&(rng<=60.0001))]:
                name=mode+'_'+subset;matrix=cm(y,p[mode].argmax(1),mask);add(row['split'],row['source'],name,matrix)
                entry['points'][name]={k:v for k,v in summary(matrix).items() if k not in ['confusion','per_class']}
                if mask.any():
                    truth=y[mask].astype(int);prob=p[mode][mask].astype(float);base=row['split']+'/'+row['source']+'/'+name
                    nll=float(-np.log(np.maximum(prob[np.arange(len(truth)),truth],1e-12)).sum())
                    brier=float(((prob-np.eye(24)[truth])**2).sum())
                    old=calibration.setdefault(base,dict(points=0,nll_sum=0.,brier_sum=0.))
                    old['points']+=len(truth);old['nll_sum']+=nll;old['brier_sum']+=brier
        labels=gt['semantic_class'];valid=gt['valid_mask']&(labels>0);cr=gt['range_m']
        camera_coverage.append(dict(pair_id=row['pair_id'],source=row['source'],input_original_hw=[960,1504],network_hw=[480,752],
            labeled_visible_pixels=int(valid.sum()),bins=[int((valid&(cr>lo)&(cr<=hi)).sum()) for lo,hi in [(0,10),(10,30),(30,60)]],
            max_visible_range_le60m=float(cr[valid&(cr<=60)].max()) if (valid&(cr<=60)).any() else None))
        details.append(entry)
        if (i+1)%50==0:log('score_semantics',i+1,len(rows))
    by={r['pair_id']+'/'+r['source']:r for r in rows}
    for i,row in enumerate(c['rows']):
        result=load(out/'matches'/(stem(row)+'.json'));r=result['registration'];m=read(out/'matches'/(stem(row)+'.npz'))
        bg,bu=[np.asarray(poses[row['pair_id']][s]['body']) for s in ['ugv','uav']];truth=np.linalg.inv(bg)@bu
        rte,rre=None,None
        if 'candidate_t_ugv_body_uav_body' in r:
            estimate=np.asarray(r['candidate_t_ugv_body_uav_body']);rte=float(np.linalg.norm(estimate[:3,3]-truth[:3,3]))
            rre=float(np.rad2deg(Rotation.from_matrix(estimate[:3,:3]@truth[:3,:3].T).magnitude()))
        pose_rows.append(dict(pair_id=row['pair_id'],split=row['split'],accepted=r['accepted'],rte_m=rte,rre_deg=rre,
            correct_accepted=bool(r['accepted'] and rte<=.5 and rre<=3),rejection_reasons=r['rejection_reasons']))
        for direction,own,other in [('AB','ugv','uav'),('BA','uav','ugv')]:
            ur=by[row['pair_id']+'/'+other];tc,tu=[np.asarray(poses[row['pair_id']][s]['camera']) for s in [own,other]]
            gt=read(ur['labels']);a=read(ur['registration_input']);cross=np.linalg.inv(tu)@tc
            xyz=transform_points(m[direction+'_query_xyz'],cross);test=depth_residuals(xyz,a['k'],gt['depth_planar_m'])
            positive=test['matched_mask'];inside=test['inside_mask'];valid=test['valid_mask'];res=test['residual_by_ray_m']
            no_match=(~inside)|(valid&~positive&(res>0));accepted=m[direction+'_query_overlap']>=.5
            error=np.linalg.norm(m[direction+'_query_target_uv']-test['uv'],axis=1)
            pixel_matches.append(dict(pair_id=row['pair_id'],split=row['split'],direction=direction,queries=len(xyz),
                accepted_queries=int(accepted.sum()),positive=int(positive.sum()),positive_accepted=int((positive&accepted).sum()),
                no_match=int(no_match.sum()),no_match_false_accept=int((no_match&accepted).sum()),ignore=int((~(positive|no_match)).sum()),
                correct_5px=int((positive&accepted&(error<=5)).sum()),correct_1px=int((positive&accepted&(error<=1)).sum()),
                positive_median_px=float(np.median(error[positive])) if positive.any() else None))
            if direction=='AB':
                ax=transform_points(m['AB_source_xyz'],cross);at=depth_residuals(ax,a['k'],gt['depth_planar_m'])
                ae=np.linalg.norm(m['AB_target_uv']-at['uv'],axis=1);point_error=np.linalg.norm(m['AB_target_xyz']-ax,axis=1)
                for obj in result['objects']['associations']:
                    ids=np.asarray(obj['match_indices'],int);di=ids[m['AB_depth_ok'][ids]]
                    object_rows.append(dict(pair_id=row['pair_id'],split=row['split'],ugv_region=obj['ugv_region'],
                        uav_region=obj['uav_region'],semantic_class=obj['semantic_class'],votes=obj['votes'],
                        source_vote_fraction=obj['source_vote_fraction'],positive_surface_votes=int(at['matched_mask'][ids].sum()),
                        correct_5px_votes=int((at['matched_mask'][ids]&(ae[ids]<=5)).sum()),native_3d_votes=len(di),
                        within_0_25m=int((point_error[di]<=.25).sum()),native_median_m=float(np.median(point_error[di])) if len(di) else None,
                        identity_gt_available=False))
        if (i+1)%50==0:log('score_correspondence',i+1,len(c['rows']))
    semantic_summary={k:summary(v) for k,v in matrices.items()};pose_summary={};match_summary={};object_summary={}
    for base,v in calibration.items():v.update(nll=v['nll_sum']/v['points'],brier=v['brier_sum']/v['points'])
    for split in ['train','validation','test']:
        selected=[r for r in pose_rows if r['split']==split];accepted=[r for r in selected if r['accepted']];correct=sum(r['correct_accepted'] for r in accepted)
        pose_summary[split]=dict(total=len(selected),correct_accepted=correct,wrong_accepted=len(accepted)-correct,rejected=len(selected)-len(accepted),
            accepted_median_translation_m=float(np.median([r['rte_m'] for r in accepted])) if accepted else None,
            accepted_median_rotation_deg=float(np.median([r['rre_deg'] for r in accepted])) if accepted else None,
            threshold_counts={f'{d}m_{ang}deg':sum(r['rte_m']<=d and r['rre_deg']<=ang for r in accepted) for d in [.25,.5,1.] for ang in [1,3,5]})
        selected=[r for r in pixel_matches if r['split']==split]
        match_summary[split]={k:sum(r[k] for r in selected) for k in ['queries','accepted_queries','positive','positive_accepted','no_match','no_match_false_accept','ignore','correct_5px','correct_1px']}
        selected=[r for r in object_rows if r['split']==split]
        object_summary[split]=dict(associations=len(selected),**{k:sum(r[k] for r in selected) for k in
            ['votes','positive_surface_votes','correct_5px_votes','native_3d_votes','within_0_25m']},identity_accuracy=None)
    maps=load(out/'maps/manifest.json');map_summary={}
    placement={}
    for split in ['train','validation','test']:
        ss=[s for s in maps if s['split']==split];map_summary[split]={}
        for mode in ss[0]['maps']:
            map_summary[split][mode]={subset:summary(sum((np.asarray(s['maps'][mode]['scores'][subset]['confusion']) for s in ss),np.zeros((24,24),np.int64))) for subset in ['all','B']}
        pp=[p for s in ss for p in load(out/'maps'/(s['session']+'_point_placement.json'))]
        placement[split]={k:sum(p[k] for p in pp) for k in ['points','over_0_1m']}
    save(out/'semantic_summary.json',semantic_summary);save(out/'semantic_per_view.json',details);save(out/'probability_metrics.json',calibration)
    save(out/'camera_coverage.json',camera_coverage);save(out/'pose_per_pair.json',pose_rows);save(out/'pose_summary.json',pose_summary)
    save(out/'surface_correspondence_per_pair.json',pixel_matches);save(out/'surface_correspondence_summary.json',match_summary)
    save(out/'object_association_evaluation.json',object_rows);save(out/'object_summary.json',object_summary);save(out/'map_summary.json',map_summary)
    import csv
    with (out/'evaluation.csv').open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['stage','split','source_or_method','subset','total','correct','wrong','unknown','accuracy','macro_iou'])
        for name,v in semantic_summary.items():
            split,source,subset=name.split('/');writer.writerow(['semantics',split,source,subset,*[v[k] for k in ['total','correct','wrong','unknown','accuracy','macro_iou']]])
        for split,methods in map_summary.items():
            for mode,subsets in methods.items():
                for subset,v in subsets.items():writer.writerow(['map',split,mode,subset,*[v[k] for k in ['total','correct','wrong','unknown','accuracy','macro_iou']]])
    save(out/'results.json',dict(semantics=semantic_summary,pose=pose_summary,surface_correspondence=match_summary,
        objects=object_summary,maps=map_summary,point_placement=placement,limitations=[
            'Original point-only flow; no dense segmentation or missing-pixel geometry',
            'Within-map spatial holdout, exposed development route, not independent final test',
            'Spatial snapshots, no continuous dynamics or original scan timing',
            'Frozen DINO backbone and new trained pillar semantic heads; uncalibrated',
            'Prediction point components are object candidates; independent object identity GT unavailable',
            'Map reference is all labeled native ROI returns, not independent complete world GT',
            'Single-agent GT motion prior, no odometry error robustness claim',
            'Original .2m/.1m SurfaceMap average contract accelerated in batches, fidelity separately checked',
            'Lidar-only ablation zeros RGB on a dropout-trained fused head; not a separately trained model']))


def render(c,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    (out/'figures').mkdir()
    colors=np.array([[.45,.45,.45],[.55,.35,.15],[.3,.65,.2],[.65,.6,.5],[.3,.3,.3],[.4,.2,.1],
        [.05,.5,.2],[.8,.4,.15],[.85,.75,.2],[.2,.4,.9],[.9,.95,1],[.35,.25,.1],
        [.3,.6,.4],[.6,.6,.65],[.8,.5,.5],[.25,.25,.25],[.8,.3,.7],[.85,.25,.1],
        [.85,.7,.45],[.4,.7,1],[.95,.1,.1],[.9,.5,.2],[.8,.3,.5],[.1,.4,.05]])
    views=load(out/'prepared.json')['rows'];by={r['pair_id']+'/'+r['source']:r for r in views}
    for session in c['sessions']:
        rows=[r for r in c['rows'] if r['session']==session];sample=rows[len(rows)//2]
        fig,axes=plt.subplots(2,3,figsize=(15,7),constrained_layout=True)
        for ai,(ag,source) in enumerate(AGENTS):
            row=by[sample['pair_id']+'/'+source];a=read(row['input']);p=read(out/'predictions'/(stem(row,source)+'.npz'))
            target=read(out/'targets'/(stem(row,source)+'.npz'));y=target['labels_3d'];pred=p['probability'].argmax(1);v=a['rgb_visible']
            for j in range(3):axes[ai,j].imshow(a['rgb']);axes[ai,j].axis('off')
            uv=a['uv'][v]
            axes[ai,1].scatter(uv[:,0],uv[:,1],c=colors[y[v]],s=2)
            axes[ai,2].scatter(uv[:,0],uv[:,1],c=colors[pred[v]],s=2)
            for j,title in enumerate(['RGB input','Actual native points / labels (gray=unassigned)','Actual native points / DINO+pillar prediction']):
                axes[ai,j].set_title(source.upper()+' / '+title,fontsize=10)
        fig.suptitle(session+' / middle frame '+sample['frame']+' / 16384 actual points per agent / no dense segmentation')
        fig.savefig(out/'figures'/(session+'_points.png'),dpi=130);plt.close(fig)
        fig,axes=plt.subplots(1,3,figsize=(16,5),constrained_layout=True)
        for ax,mode in zip(axes,['ugv','gt','estimated']):
            a=read(out/'maps'/(session+'_'+mode+'.npz'));xyz=a['points_world'];label=a['probability'].argmax(1)
            choose=np.arange(0,len(xyz),max(1,len(xyz)//150000))
            ax.scatter(xyz[choose,0],xyz[choose,1],c=colors[label[choose]],s=.25)
            ax.set_aspect('equal');ax.set_title(mode+f' / {len(xyz)} 3D surfaces');ax.set_xlabel('World NED X (m)');ax.set_ylabel('World NED Y (m)')
        fig.suptitle(session+' / final TTL30s map; top view overlays heights; full 3D retained in NPZ')
        fig.savefig(out/'figures'/(session+'_maps.png'),dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),constrained_layout=True)
    for model in load(out/'heads/training.json')['models']:
        ax.plot([e['epoch'] for e in model['epochs']],[e['loss'] for e in model['epochs']],label=model['source'])
    ax.set_title('DINOv3 + pillar point training loss');ax.set_xlabel('Fixed epoch');ax.set_ylabel('Weighted CE');ax.legend()
    fig.savefig(out/'figures/training.png',dpi=150);plt.close(fig)


def verify(c,out):
    rows=load(out/'prepared.json')['rows'];training=load(out/'heads/training.json');checks={}
    checks['1024_pairs_2048_views']=len(rows)==2048 and len(c['rows'])==1024
    checks['splits_fixed']=Counter(r['split'] for r in c['rows'])=={'train':503,'validation':233,'test':288}
    checks['training_final20_actual_updates']=all(len(m['epochs'])==20 and all(e['updates']==503 for e in m['epochs']) and m['initial']!=m['final'] for m in training['models'])
    checks['2048_point_outputs']=all(r['points']==16384 for r in load(out/'predictions/counts.json'))
    checks['all_registration_and_object_records']=len(load(out/'matches/registrations.json'))==1024 and all((out/'matches'/(stem(r)+'.json')).exists() for r in c['rows'])
    for stage in ['features','heads','predictions','matches']:
        a=load(out/stage/'access.json');checks[stage+'_GT_denied']=len(a['denied'])>=2
    checks['sources_unchanged']=all(sha256_file(p)==digest for p,digest in load(out/'source_sha256.json').items())
    coverage=load(out/'coverage.json');camera=load(out/'camera_coverage.json')
    checks['60m_actual_input_no_30m_crop']=all(r['range_max_m']<=60.0001 for r in coverage) and sum(r['bins'][2] for r in coverage)>0
    checks['camera_30_60m_actual_support']=sum(r['bins'][2] for r in camera)>0
    checks['canopy_above_old_5m_preserved']=sum(r['above_old_5m_crop'] for r in coverage)>0
    checks['all_columns1024']=all(r['covered_columns']==1024 for r in coverage)
    events=[e for session in c['sessions'] for e in load(out/'maps'/(session+'_events.json'))]
    checks['rejected_remote_zero_write']=all(e['writes']==0 for e in events if not e['registered'])
    checks['all_budget_points_consumed']=all(e['points']==16384 for e in events)
    checks['zero_capacity_truncation']=all(e['point_actions'].get('map_capacity',0)==0 for e in events)
    checks['batch_matches_original_SurfaceMap']=load(out/'maps/batch_equivalence.json')['passed']
    checks['complete_map_per_pair_scores']=len(load(out/'maps/per_pair.json'))==1024
    checks['evaluation_artifacts']=all((out/p).exists() for p in ['evaluation.csv','results.json','object_association_evaluation.json'])
    decision=dict(engineering_complete=all(checks.values()),checks=checks,default_promoted=False,
        independent_final_test=False,object_identity_accuracy_available=False,independent_world_GT_available=False,
        dense_image_output=False,full_60m_visibility_guaranteed=False)
    save(out/'acceptance.json',decision)
    manifest={str(p.relative_to(out)):sha256_file(p) for p in sorted(out.rglob('*')) if p.is_file() and p.name not in ['artifact_manifest.json','run_status.json']}
    save(out/'artifact_manifest.json',manifest);print(json.dumps(decision),flush=True)
    assert decision['engineering_complete'],decision


def main():
    p=argparse.ArgumentParser();p.add_argument('--stage',required=True,choices=['prepare','targets','features','train','predict','match','mapping','score','render','verify'])
    p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--resume',action='store_true')
    a=p.parse_args();c=load(a.config);c['_resume']=a.resume;a.output.mkdir(parents=True,exist_ok=True)
    globals()[a.stage](c,a.output)


if __name__=='__main__':main()
