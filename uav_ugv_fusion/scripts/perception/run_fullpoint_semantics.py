#!/usr/bin/env python3
"""Fixed two-split, full native return semantic experiment and bounded timing.

Targets are generated separately. Prediction and training enforce file access
contracts; only small readable evaluation results survive final cleanup.
"""
import argparse
from collections import Counter
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
import numpy as np
from PIL import Image
import run_resampled_full_pipeline as base
from uav_ugv_fusion.recording import sha256_file

save, load, read, stem = base.save, base.load, base.read, base.stem


def rows(c):
    result = load(Path(c['reference'])/'prepared.json')['rows']
    return [dict(r, split='validation' if r['session']==c['validation_session'] else 'train') for r in result]


def path_for(out, r, kind):
    return out/kind/(stem(r,r['source'])+'.npz')


def feature_path(c,r):
    return Path(c['features'])/(stem(r,r['source'])+'.npz')


def checkpoint(c, out, variant, source):
    return (Path(c['reference'])/'heads' if variant=='historical' else out/'heads'/variant)/(source+'.pt')


def locked_access(allowed, protected):
    allowed={Path(p).resolve() for p in allowed};roots=[Path(p).resolve() for p in protected];opened=set()
    def hook(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        p=Path(args[0]).resolve();mode=args[1];flags=args[2]
        writing=(isinstance(mode,str) and any(v in mode for v in 'wax+')) or (isinstance(flags,int) and bool(flags&3))
        if writing:return
        if any(p.is_relative_to(root) for root in roots):
            if p not in allowed:raise PermissionError('Stage input denied: '+str(p))
            opened.add(str(p))
    sys.addaudithook(hook)
    return opened


def load_semantic_checkpoint(path, *, device='cuda'):
    import torch
    from uav_ugv_fusion.models.pillar_semantic import MatchedSemanticModel
    saved = torch.load(path, map_location='cpu', weights_only=True)
    state = saved['point']
    architecture = saved.get('architecture')
    if architecture == 'layered_pillar_v1':
        if 'layer_config' not in saved:
            raise ValueError('Layered checkpoint lacks its frozen layer configuration')
        m = MatchedSemanticModel('layered_pillar', layer_config=saved['layer_config'])
    elif architecture in (None, 'pillar', 'stat'):
        inferred = 'pillar' if 'lidar.pfn.0.weight' in state else 'stat'
        if architecture is not None and architecture != inferred:
            raise ValueError('Checkpoint architecture and parameter keys disagree')
        m = MatchedSemanticModel(inferred)
    else:
        raise ValueError('Unknown checkpoint architecture: ' + str(architecture))
    m = m.to(device).eval()
    m.load_state_dict(state, strict=True)
    return m


def model(c,out,variant,source, *, device='cuda'):
    return load_semantic_checkpoint(checkpoint(c,out,variant,source), device=device)


def grouped(a):
    from uav_ugv_fusion.models.pillar_semantic import pillar_inputs
    if 'group_decorated' in a:
        return {k[6:]:int(v) if np.ndim(v)==0 else v for k,v in a.items() if k.startswith('group_')}
    return pillar_inputs(a['points_sensor_m'],.5)


def frame_args(a,patch, *, model=None, device='cuda', rgb_projection=None):
    import torch
    from torch.nn import functional as F
    def t(v,dtype=torch.float32):return torch.as_tensor(np.array(v,copy=True),dtype=dtype,device=device)
    if getattr(model, 'kind', None) == 'layered_pillar':
        from uav_ugv_fusion.models.layered_pillar import layered_inputs
        if 'layer_points' not in a:
            raise ValueError('Layered model needs own deskewed gravity coordinates')
        g = a.get('_layered_grouping')
        if g is None:
            g = layered_inputs(a['points_sensor_m'], a['layer_points'], **model.layer_config)
        group = {k:t(v,torch.int64 if np.issubdtype(v.dtype,np.integer) else torch.float32)
                 if isinstance(v,np.ndarray) else v for k,v in g.items()}
    else:
        g=a['_pillar_grouping'] if '_pillar_grouping' in a else grouped(a)
        group={k:t(v,torch.int64 if k in ['order','counts','inverse','flat'] else torch.float32) if isinstance(v,np.ndarray) else v for k,v in g.items()}
    grid=patch if torch.is_tensor(patch) else t(patch)[None]
    uv = t(a['uv'])
    vis = t(a['rgb_visible'])
    width = grid.shape[1] if rgb_projection is None else rgb_projection.out_features
    sample = grid.new_zeros((len(uv), width))
    visible = torch.as_tensor(np.flatnonzero(a['rgb_visible']), device=uv.device)
    for ids in visible.split(4096):
        if not len(ids):
            continue
        coords = (uv[ids]+.5)/uv.new_tensor([752, 480])*2-1
        coords = torch.nan_to_num(coords, nan=-10000., posinf=10000., neginf=-10000.)
        patch_values = F.grid_sample(grid, coords.reshape(1,1,-1,2),
                                     align_corners=False, padding_mode='zeros')[0,:,0].T
        features = F.normalize(patch_values, dim=1)
        if rgb_projection is not None:
            features = rgb_projection(features)
        sample.index_copy_(0, ids, features)
    return (t(a['points_sensor_m']),t(a['statistics']),group,sample,vis,t(a['geometric_quality']))


def native_input(c,r,packet,calib,cams,body,rgb,variant):
    from uav_ugv_fusion.spatial_inputs import native_geometry
    from uav_ugv_fusion.geometry import transform_points
    from uav_ugv_fusion.lidar_projection import ue_body_world_ned
    from uav_ugv_fusion.recording import snapshot_camera
    from uav_ugv_fusion.task_region import task_mask,coordinates
    from uav_ugv_fusion.understory_inputs import select_understory_points
    from uav_ugv_fusion.models.lidar_encoder import voxel_statistics
    geo=native_geometry(packet[r['agent']],cams[r['agent']],calib['local_ned_origins_ue_cm'][r['agent']],body,width=752,height=480)
    tc,k=snapshot_camera(cams[r['agent']]);tb=ue_body_world_ned(cams[r['agent']]);bg=ue_body_world_ned(cams['Husky1'])
    world=transform_points(geo['points_camera'],tc)
    roi=(np.linalg.norm(geo['points_sensor_m'],axis=1)<=60+1e-5)&task_mask(world,body,bg[:3,:3],front_m=60,rear_m=6,radius_m=60,vertical_m=60)
    local=coordinates(world,bg[:3,3],bg[:3,:3])
    ids=np.arange(len(geo['ray_index']))
    if variant=='budget':
        eligible=np.flatnonzero(roi)
        picked,_=select_understory_points(local[eligible],geo['rgb_visible'][eligible],stem(r,r['source']),**c['sampling'])
        ids=eligible[picked]
    assert len(ids)<=c['point_limit'] and len(np.unique(geo['ray_index'][ids]))==len(ids)
    a={k:geo[k][ids] for k in ['points_sensor_m','uv','rgb_visible','geometric_quality','ray_index']}
    a.update(rgb=rgb,points_camera=geo['points_camera'][ids],k=k,
             statistics=voxel_statistics(a['points_sensor_m']) if variant=='budget' else np.empty((len(ids),0),np.float32))
    return a,dict(roi=roi,local=local,total_slots=geo['total_ray_slots'],raw_returns=len(geo['ray_index']))


def inventory(c,out):
    a=load(Path(c['reference'])/'input_checks.json');summary={}
    for s in ['ugv','uav']:
        summary[s]={}
        for key in ['raw_returns','roi_returns']:
            x=np.array([r[key] for r in a if r['source']==s])
            summary[s][key]=dict(n=len(x),min=int(x.min()),max=int(x.max()),mean=float(x.mean()),p50=float(np.median(x)),p95=float(np.percentile(x,95)))
    save(out/'historical_point_counts.json',summary)


def benchmark(c,out):
    import torch
    from prepare_spatial_inputs_v2 import load_pair
    from uav_ugv_fusion.models.pillar_semantic import pillar_inputs
    torch=base.initialize(c);inventory(c,out)
    chosen=[r for r in rows(c) if r['frame'] in c['timing_frames'] and r['split']=='validation']
    assert len(chosen)==2*len(c['timing_frames'])
    dino=torch.hub.load(c['dino_repo'],'dinov3_vitb16',source='local',pretrained=False).cuda().eval().requires_grad_(False)
    assert sha256_file(c['dino_weights'])==c['dino_sha256']
    dino.load_state_dict(torch.load(c['dino_weights'],map_location='cpu',weights_only=True),strict=True)
    models={s:model(c,out,'historical',s) for s in ['ugv','uav']}
    records=[];equivalence=[]
    def sync():torch.cuda.synchronize()
    for ri,r in enumerate(chosen):
        tick=time.perf_counter();packet,calib,cams,body,_=load_pair(Path(c['raw'])/r['session'],r['frame'])
        with Image.open(r['rgb']) as im:rgb=np.asarray(im.convert('RGB').resize((752,480),Image.Resampling.BILINEAR))
        io_ms=(time.perf_counter()-tick)*1000
        for variant in ['budget','full']:
            for repeat in range(-c['warmup'],c['repeats']):
                sync();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                a,_=native_input(c,r,packet,calib,cams,body,rgb,variant)
                g=pillar_inputs(a['points_sensor_m'],.5);a.update({'group_'+k:np.asarray(v) for k,v in g.items()})
                prep=(time.perf_counter()-start)*1000
                rgbt=torch.as_tensor(rgb.transpose(2,0,1).copy(),device='cuda').float()[None]/255
                mean=rgbt.new_tensor([.485,.456,.406])[None,:,None,None];std=rgbt.new_tensor([.229,.224,.225])[None,:,None,None]
                sync();dt=time.perf_counter()
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    token=dino.forward_features((rgbt-mean)/std)['x_norm_patchtokens']
                patch=token.float().transpose(1,2).reshape(1,768,30,47).half().float()
                sync();dino_ms=(time.perf_counter()-dt)*1000;ft=time.perf_counter()
                args=frame_args(a,patch);sync();feature_ms=(time.perf_counter()-ft)*1000;ht=time.perf_counter()
                with torch.inference_mode():prob=models[r['source']](*args).softmax(1)
                sync();head_ms=(time.perf_counter()-ht)*1000;ot=time.perf_counter()
                labels=prob.argmax(1).cpu().numpy();sync();output_ms=(time.perf_counter()-ot)*1000
                total=(time.perf_counter()-start)*1000
                assert len(labels)==len(a['ray_index']) and torch.isfinite(prob).all() and torch.allclose(prob.sum(1),torch.ones(len(labels),device='cuda'),atol=1e-5)
                if repeat>=0:
                    records.append(dict(pair_id=r['pair_id'],source=r['source'],variant=variant,repeat=repeat,points=len(labels),file_decode_ms=io_ms,
                        preprocessing_ms=prep,dino_ms=dino_ms,feature_transfer_ms=feature_ms,head_ms=head_ms,output_ms=output_ms,
                        total_decoded_to_labels_ms=total,network_ms=dino_ms+feature_ms+head_ms+output_ms,
                        peak_cuda_bytes=torch.cuda.max_memory_allocated()))
            if variant=='budget':
                old=read(r['input']);equivalence.append(dict(pair_id=r['pair_id'],source=r['source'],rays_equal=bool(np.array_equal(a['ray_index'],old['ray_index']))))
                assert equivalence[-1]['rays_equal']
        print(json.dumps(dict(stage='benchmark',view=ri+1,total=len(chosen))),flush=True)
    with (out/'latency_samples.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    summary={}
    for s in ['ugv','uav']:
        for v in ['budget','full']:
            selected=[r for r in records if r['source']==s and r['variant']==v];summary[s+'/'+v]={}
            for k in records[0]:
                if k.endswith('_ms') or k in ['points','peak_cuda_bytes']:
                    x=[r[k] for r in selected];summary[s+'/'+v][k]=dict(mean=float(np.mean(x)),p50=float(np.median(x)),p95=float(np.percentile(x,95)),max=float(max(x)))
    save(out/'latency.json',dict(summary=summary,samples=len(records),warmup=c['warmup'],repeats=c['repeats'],batch=1,
        device=torch.cuda.get_device_name(),torch=torch.__version__,head_precision='float32, TF32 disabled',backbone_precision='bfloat16',
        scope='decoded raw native + resized RGB to CPU predicted labels; disk decode separately; serial dual-end; no sensor/network/RoMa/map',
        allpoint_head='historical head, same architecture and cost as trained candidate',equivalence=equivalence))


def prepare(c,out):
    from prepare_spatial_inputs_v2 import load_pair
    from uav_ugv_fusion.understory_inputs import lower_surface
    from uav_ugv_fusion.models.pillar_semantic import pillar_inputs
    rr=rows(c);(out/'inputs').mkdir();(out/'evaluation').mkdir();bindings={};record=[];current=None
    for i,r in enumerate(rr):
        if current!=r['pair_id']:
            packet,calib,cams,body,paths=load_pair(Path(c['raw'])/r['session'],r['frame']);current=r['pair_id']
            for p in paths:bindings[str(p.resolve())]=sha256_file(p)
        with Image.open(r['rgb']) as im:rgb=np.asarray(im.convert('RGB').resize((752,480),Image.Resampling.BILINEAR))
        a,detail=native_input(c,r,packet,calib,cams,body,rgb,'full');old=read(r['input'])
        lookup=np.full(131072,-1,np.int64);lookup[a['ray_index']]=np.arange(len(a['ray_index']));idx=lookup[old['ray_index']]
        assert (idx>=0).all() and np.array_equal(a['points_sensor_m'][idx],old['points_sensor_m'])
        assert np.allclose(a['uv'][idx],old['uv'],equal_nan=True,atol=1e-5)
        g=pillar_inputs(a['points_sensor_m'],.5);a.update({'group_'+k:np.asarray(v) for k,v in g.items()})
        hag,known=lower_surface(detail['local']);low=known&(hag>=-.35)&(hag<=3)
        np.savez(path_for(out,r,'inputs'),**{k:v for k,v in a.items() if k not in ['points_camera','k']})
        np.savez(path_for(out,r,'evaluation'),points_camera=a['points_camera'],k=a['k'],ray_index=a['ray_index'],
                 roi=detail['roi'],low=low,baseline_indices=idx)
        p=path_for(out,r,'inputs');ep=path_for(out,r,'evaluation')
        bindings[r['rgb']]=sha256_file(r['rgb']);bindings[r['input']]=sha256_file(r['input']);bindings[str(feature_path(c,r))]=sha256_file(feature_path(c,r))
        rec=dict(r,full_input=str(p.resolve()),full_sha256=sha256_file(p),evaluation_sha256=sha256_file(ep),
            points=len(a['ray_index']),roi_points=int(detail['roi'].sum()),low_points=int(low.sum()),ray_slots=detail['total_slots'])
        record.append(rec)
        if (i+1)%32==0:print(json.dumps(dict(stage='prepare',views=i+1,total=len(rr))),flush=True)
    save(out/'prepared.json',dict(rows=record));save(out/'source_sha256.json',bindings)
    save(out/'split.json',dict(policy='whole paths 1,2,4 train / path3 validation',pairs=dict(Counter(r['split'] for r in rr if r['source']=='ugv')),
        sessions={s:dict(split=next(r['split'] for r in rr if r['session']==s),pairs=sum(r['source']=='ugv' and r['session']==s for r in rr)) for s in sorted({r['session'] for r in rr})}))


def targets(c,out):
    from uav_ugv_fusion.lidar_projection import depth_residuals
    (out/'targets').mkdir();rr=load(out/'prepared.json')['rows'];counts=[];bindings=load(out/'source_sha256.json')
    for i,r in enumerate(rr):
        e=read(path_for(out,r,'evaluation'));gt=read(r['labels']);d=depth_residuals(e['points_camera'],e['k'],gt['depth_planar_m'])
        truth=np.where(gt['valid_mask'],gt['semantic_class'],0);y=np.zeros(len(e['ray_index']),np.uint8)
        ids=np.flatnonzero(d['matched_mask']);uv=np.rint(d['uv'][ids]).astype(int);y[ids]=truth[uv[:,1],uv[:,0]]
        assert y.max()<24
        np.savez(path_for(out,r,'targets'),labels_3d=y,ray_index=e['ray_index'])
        oldtarget=read(Path(c['reference'])/'targets'/(stem(r,r['source'])+'.npz'))
        assert np.array_equal(y[e['baseline_indices']],oldtarget['labels_3d']),'Common target mismatch'
        bindings[r['labels']]=sha256_file(r['labels'])
        counts.append(dict(pair_id=r['pair_id'],source=r['source'],split=r['split'],points=len(y),labelled=int((y>0).sum()),
            class_counts=np.bincount(y,minlength=24).tolist(),target_sha256=sha256_file(path_for(out,r,'targets'))))
        if (i+1)%64==0:print(json.dumps(dict(stage='targets',views=i+1,total=len(rr))),flush=True)
    save(out/'target_counts.json',counts);save(out/'source_sha256.json',bindings)


def train(c,out,variant):
    import torch
    from torch.nn import functional as F
    from uav_ugv_fusion.models.pillar_semantic import MatchedSemanticModel,pillar_inputs
    torch=base.initialize(c);rr=load(out/'prepared.json')['rows'];trainrows=[r for r in rr if r['split']=='train'];records=[]
    root=out/'heads'/variant;root.mkdir(parents=True)
    inp=lambda r:Path(r['input']) if variant=='budget' else Path(r['full_input'])
    tgt=lambda r:Path(c['reference'])/'targets'/(stem(r,r['source'])+'.npz') if variant=='budget' else path_for(out,r,'targets')
    allowed=[p for r in trainrows for p in [inp(r),tgt(r),feature_path(c,r)]] + [root/(s+'.pt') for s in ['ugv','uav']]
    opened=locked_access(allowed,[out,Path(c['reference'])/'inputs',Path(c['reference'])/'targets',c['raw']])
    held=next(r for r in rr if r['split']=='validation');denied=False
    try:read(tgt(held))
    except PermissionError:denied=True
    assert denied
    for s in ['ugv','uav']:
        sr=[r for r in trainrows if r['source']==s];counts=np.zeros(24,np.int64);cache=[];cache_bytes=0
        for ri,r in enumerate(sr):
            a=read(inp(r));patch=read(feature_path(c,r))['patch'];target=read(tgt(r));y=target['labels_3d']
            assert np.array_equal(a['ray_index'],target['ray_index'])
            g=grouped(a);a.update({'group_'+k:np.asarray(v) for k,v in g.items()})
            # RGB pixels and camera metadata are not consumed by the frozen-patch head.
            a={k:v for k,v in a.items() if k in ['points_sensor_m','statistics','uv','rgb_visible','geometric_quality','ray_index'] or k.startswith('group_')}
            cache_bytes+=sum(v.nbytes for v in a.values())+patch.nbytes+y.nbytes
            if cache_bytes>18*2**30:raise MemoryError('Explicit 18 GiB per-source cache bound exceeded')
            cache.append((a,patch,y));counts+=np.bincount(y,minlength=24)
            if (ri+1)%200==0:print(json.dumps(dict(stage='cache',source=s,variant=variant,frames=ri+1,bytes=cache_bytes)),flush=True)
        observed=counts.copy();observed[0]=0;present=observed>0;weight=np.zeros(24,np.float32)
        weight[present]=np.minimum(np.sqrt(observed.sum()/observed[present]),20);weight[present]/=weight[present].mean()
        weights=torch.as_tensor(weight,device='cuda');torch.manual_seed(c['seed']);m=MatchedSemanticModel('pillar').cuda().train();initial=base.model_digest(m)
        opt=torch.optim.AdamW(m.parameters(),lr=c['learning_rate'],weight_decay=c['weight_decay']);rng=np.random.default_rng(c['seed']);hist=[]
        start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        for epoch in range(1,c['epochs']+1):
            total_loss=0.;seen=0;steps=0;pointcount=0
            for index in rng.permutation(len(sr)):
                a,patch,y=cache[index]
                args=frame_args(a,patch);labels=torch.as_tensor(y.astype(np.int64),device='cuda');valid=labels>0
                assert valid.any();keep=(torch.rand(len(y),device='cuda')>=.5).float()
                logits=m(*args[:4],args[4]*keep,args[5]);loss=F.cross_entropy(logits[valid],labels[valid],weight=weights)
                assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(m.parameters(),5.);assert torch.isfinite(grad)
                opt.step();total_loss+=float(loss.detach());seen+=int(valid.sum());steps+=1;pointcount+=len(y)
            rec=dict(epoch=epoch,loss=total_loss/steps,updates=steps,labelled_points=seen,input_points=pointcount,seconds=time.perf_counter()-start)
            assert steps==791 and seen==int(observed.sum());hist.append(rec)
            print(json.dumps(dict(stage='train',source=s,variant=variant,**rec)),flush=True)
            # Recoverable execution checkpoint; only final models remain on delivery.
            torch.save(dict(point={k:v.detach().cpu() for k,v in m.state_dict().items()},epoch=epoch,seed=c['seed']),root/(s+'.pt'))
        final=base.model_digest(m);assert final!=initial
        records.append(dict(source=s,variant=variant,frames=len(sr),initial=initial,final=final,class_counts=counts.tolist(),class_weights=weight.tolist(),
            epochs=hist,cache_bytes=cache_bytes,sha256=sha256_file(root/(s+'.pt')),peak_cuda_bytes=torch.cuda.max_memory_allocated()))
        del m,opt,args,logits,loss,cache,a,patch,y;gc.collect();torch.cuda.empty_cache()
    save(root/'training.json',dict(models=records,train_pairs=791,fixed_final_epoch=True,validation_read_blocked=denied))
    save(root/'access.json',dict(opened=sorted(opened),heldout_labels_used=False))


def predict(c,out):
    import torch
    torch=base.initialize(c);rr=[r for r in load(out/'prepared.json')['rows'] if r['split']=='validation'];(out/'predictions').mkdir()
    models={(v,s):model(c,out,v,s) for v in ['historical','budget','full'] for s in ['ugv','uav']}
    allowed=[p for r in rr for p in [r['input'],r['full_input'],feature_path(c,r)]]
    opened=locked_access(allowed,[out,Path(c['reference'])/'targets',c['raw']])
    denied=False
    try:read(path_for(out,rr[0],'targets'))
    except PermissionError:denied=True
    assert denied
    for i,r in enumerate(rr):
        a=read(r['input']);f=read(r['full_input']);patch=read(feature_path(c,r))['patch'];lookup=np.full(131072,-1,int);lookup[f['ray_index']]=np.arange(len(f['ray_index']));idx=lookup[a['ray_index']];assert (idx>=0).all()
        result=dict(ray_index=f['ray_index'],baseline_indices=idx)
        for data,inputkind in [(a,'budget'),(f,'full')]:
            args=frame_args(data,patch)
            for v in ['historical','budget','full']:
                with torch.inference_mode():p=models[v,r['source']](*args).softmax(1)
                assert torch.isfinite(p).all() and torch.allclose(p.sum(1),torch.ones(len(p),device='cuda'),atol=1e-5)
                result[v+'_'+inputkind]=p.argmax(1).cpu().numpy().astype(np.uint8)
        np.savez(path_for(out,r,'predictions'),**result)
        if (i+1)%32==0:print(json.dumps(dict(stage='predict',views=i+1,total=len(rr))),flush=True)
    save(out/'prediction_access.json',dict(opened=sorted(opened),labels_used=False,denied_probe=denied))


def matrix(y,p,mask):
    keep=mask&(y>0);return np.bincount(y[keep].astype(int)*24+p[keep].astype(int),minlength=576).reshape(24,24)


def score(c,out):
    rr=[r for r in load(out/'prepared.json')['rows'] if r['split']=='validation'];totals={};per=[]
    for r in rr:
        p=read(path_for(out,r,'predictions'));e=read(path_for(out,r,'evaluation'));t=read(path_for(out,r,'targets'));a=read(r['full_input']);y=t['labels_3d'];idx=e['baseline_indices']
        assert np.array_equal(t['ray_index'],p['ray_index']) and np.array_equal(e['ray_index'],p['ray_index'])
        distance=np.linalg.norm(a['points_sensor_m'],axis=1)
        masks=dict(all=np.ones(len(y),bool),roi=e['roi'],low_roi=e['roi']&e['low'],near10=distance<=10,range10_30=(distance>10)&(distance<=30),far30=distance>30)
        for name in [k for k in p if k not in ['ray_index','baseline_indices']]:
            indices=np.arange(len(y)) if name.endswith('_full') else idx
            for subset,mask in masks.items():
                m=matrix(y[indices],p[name],mask[indices]);key='/'.join([r['source'],name,subset]);totals.setdefault(key,np.zeros((24,24),np.int64));totals[key]+=m
                per.append(dict(pair_id=r['pair_id'],source=r['source'],variant=name,subset=subset,labelled=int(m.sum()),correct=int(m.trace())))
            if name.endswith('_full'):
                for subset,mask in masks.items():
                    m=matrix(y[idx],p[name][idx],mask[idx]);key='/'.join([r['source'],name+'_common',subset]);totals.setdefault(key,np.zeros((24,24),np.int64));totals[key]+=m
        if r['frame'] in c['figure_frames']:render(c,out,r,p,e,y)
    result={}
    for key,m in totals.items():
        union=m.sum(0)+m.sum(1)-m.diagonal();present=m.sum(1)>0;iou=np.divide(m.diagonal(),union,out=np.zeros(24),where=union>0)
        result[key]=dict(labelled=int(m.sum()),correct=int(m.trace()),accuracy=float(m.trace()/max(1,m.sum())),macro_iou=float(iou[present].mean()),
            class_iou=iou.tolist(),class_gt=m.sum(1).tolist(),confusion=m.tolist())
    save(out/'scores.json',result)
    with (out/'scores_per_view.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(per[0]));w.writeheader();w.writerows(per)
    capability={}
    for s in ['ugv','uav']:
        old=result[s+'/budget_budget/low_roi'];new=result[s+'/full_full_common/low_roi']
        assert old['labelled']==new['labelled']
        capability[s]=dict(same_ray_labelled=old['labelled'],macro_iou_delta=new['macro_iou']-old['macro_iou'],
            small_rock_iou_delta=new['class_iou'][13]-old['class_iou'][13],twig_iou_delta=new['class_iou'][17]-old['class_iou'][17])
        capability[s]['all_primary_criteria_improved']=capability[s]['macro_iou_delta']>=0 and capability[s]['small_rock_iou_delta']>0 and capability[s]['twig_iou_delta']>0
    save(out/'capability.json',capability)


def render(c,out,r,p,e,y):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from uav_ugv_fusion.geometry import project
    uv,front=project(e['points_camera'],e['k']);ids=e['baseline_indices'];valid=front&(y>0);common=ids[valid[ids]]
    with Image.open(r['rgb']) as im:rgb=np.asarray(im)
    fig,axes=plt.subplots(1,3,figsize=(18,5),layout='constrained')
    variants=[('historical_budget','Old 503 pairs / 16k'),('budget_budget','New 791 pairs / 16k'),('full_full','New 791 pairs / all returns')]
    for ax,(name,title) in zip(axes,variants):
        ax.imshow(rgb);pred=p[name] if name.endswith('_full') else p[name][valid[ids]]
        correct=pred[common]==y[common] if name.endswith('_full') else pred==y[common]
        ax.scatter(uv[common,0],uv[common,1],c=np.where(correct,'#20e080','#f83242'),s=1.5,alpha=.8)
        ax.set_title(title+'\nSame FOV-labelled rays: green correct, red wrong');ax.set_xlim(0,1504);ax.set_ylim(960,0);ax.axis('off')
    fig.suptitle(r['frame']+' '+r['source'].upper()+' | same '+str(len(common))+' labelled rays; no dense filling')
    (out/'figures').mkdir(exist_ok=True);fig.savefig(out/'figures'/(r['frame']+'_'+r['source']+'.png'),dpi=120);plt.close(fig)


def verify(c,out):
    rr=load(out/'prepared.json')['rows'];assert len(rr)==2048
    assert Counter(r['split'] for r in rr)==dict(train=1582,validation=466)
    tr={r['session'] for r in rr if r['split']=='train'};va={r['session'] for r in rr if r['split']=='validation'};assert not tr&va
    for v in ['budget','full']:
        d=load(out/'heads'/v/'training.json');assert d['train_pairs']==791 and d['validation_read_blocked']
        for m in d['models']:
            assert len(m['epochs'])==20 and all(h['updates']==791 for h in m['epochs'])
            assert sha256_file(out/'heads'/v/(m['source']+'.pt'))==m['sha256']
    bindings=load(out/'source_sha256.json');changed=[p for p,h in bindings.items() if sha256_file(p)!=h];assert not changed
    for r in rr:assert sha256_file(r['full_input'])==r['full_sha256']
    points={s:dict(min=min(r['points'] for r in rr if r['source']==s),max=max(r['points'] for r in rr if r['source']==s),mean=float(np.mean([r['points'] for r in rr if r['source']==s]))) for s in ['ugv','uav']}
    save(out/'acceptance.json',dict(engineering_complete=True,observations=len(rr),splits=load(out/'split.json'),points=points,source_files_unchanged=len(bindings),
        capability=load(out/'capability.json'),full_native_no_padding=True,normal_supervision_contract='FOV labels; outside ignored',
        maps_or_roma_rerun=False,independent_final_test=False,default_replaced=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['benchmark','prepare','targets','train','predict','score','verify']);p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--variant',choices=['budget','full'])
    args=p.parse_args();c=load(args.config);out=args.output.resolve()
    if args.stage=='train':train(c,out,args.variant)
    else:globals()[args.stage](c,out)


if __name__=='__main__':main()
