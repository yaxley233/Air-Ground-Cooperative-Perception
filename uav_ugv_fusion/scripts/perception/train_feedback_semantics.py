#!/usr/bin/env python3
"""Fixed train-only UGV hard-example adaptation declared before implementation."""
import argparse,gc,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import run_fullpoint_semantics as full
import run_resampled_full_pipeline as base

def main():
 p=argparse.ArgumentParser();p.add_argument('--task',type=Path,required=True);p.add_argument('--config',default='training_config.json');a=p.parse_args();task=a.task.resolve()
 root=Path(__file__).resolve().parents[2];source=root/'assets/fullpoint/e2e'
 c=base.load(root/'configs/fullpoint/config.json');cfg=base.load(task/a.config);c['seed']=cfg['seed'];base.initialize(c)
 rows=base.load(source/'prepared.json')['rows'];train=[r for r in rows if r['source']=='ugv' and r['split']=='train']
 out=task/cfg.get('model_name','model');(out/'heads/full').mkdir(parents=True,exist_ok=False)
 # Reference existing input paths; do not copy datasets or inherited weights.
 base.save(out/'prepared.json',dict(rows=rows))
 (out/'heads/full/uav.pt').symlink_to(source/'heads/full/uav.pt')
 m=full.model(c,source,'full','ugv');m.train();m.lidar.requires_grad_(False)
 teacher=full.model(c,source,'full','ugv').eval().requires_grad_(False) if cfg.get('distillation_weight',0)>0 else None
 allowed=[p for r in train for p in [r['full_input'],full.path_for(source,r,'targets'),full.feature_path(c,r)]]
 opened=full.locked_access(allowed,[source/'inputs',source/'targets',c['features']])
 held=next(r for r in rows if r['source']=='ugv' and r['split']=='validation')
 try:full.read(full.path_for(source,held,'targets'));raise RuntimeError('Held-out access was not blocked')
 except PermissionError:pass
 counts=np.zeros(24,np.int64);cache=[];bindings={}
 for i,r in enumerate(train):
  inp=Path(r['full_input']);target=full.path_for(source,r,'targets');feature=full.feature_path(c,r)
  for f in [inp,target,feature]:bindings[str(f)]=full.sha256_file(f)
  x=full.read(inp);y=full.read(target);assert np.array_equal(x['ray_index'],y['ray_index']);labels=y['labels_3d'];patch=full.read(feature)['patch']
  x={k:v for k,v in x.items() if k in ['points_sensor_m','statistics','uv','rgb_visible','geometric_quality','ray_index'] or k.startswith('group_')}
  cache.append((x,patch,labels));counts+=np.bincount(labels,minlength=24)
  if i%200==0:print(json.dumps(dict(stage='cache',frames=i+1)),flush=True)
 counts[0]=0;present=counts>0;weight=np.zeros(24,np.float32);weight[present]=np.minimum(np.sqrt(counts.sum()/counts[present]),20);weight[present]/=weight[present].mean()
 weights=torch.as_tensor(weight,device='cuda');opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
 rng=np.random.default_rng(cfg['seed']);hist=[];start=time.perf_counter()
 for epoch in range(cfg['epochs']):
  total=0.;seen=0
  for i in rng.permutation(len(cache)):
   x,patch,y=cache[i];args=list(full.frame_args(x,patch));labels=torch.as_tensor(y.astype(np.int64),device='cuda');valid=labels>0
   if rng.random()<cfg['rgb_frame_dropout']:args[4]=torch.zeros_like(args[4])
   logits=m(*args);factor=np.where(np.linalg.norm(x['points_sensor_m'],axis=1)<=cfg['near_m'],cfg['near_weight'],1.)
   factor*=np.where(np.isin(y,cfg['risk_classes']),cfg['risk_weight'],1.)
   factor=torch.as_tensor(factor,dtype=torch.float32,device='cuda')[valid]
   losses=F.cross_entropy(logits[valid],labels[valid],weight=weights,reduction='none')
   loss=(losses*factor).sum()/(weights[labels[valid]]*factor).sum()
   if teacher is not None:
    with torch.no_grad():target_probability=teacher(*full.frame_args(x,patch))[valid].softmax(1)
    loss+=cfg['distillation_weight']*F.kl_div(logits[valid].log_softmax(1),target_probability,reduction='batchmean')
   if cfg.get('unsafe_probability_weight',0)>0:
    hard=torch.as_tensor(np.isin(y,cfg['hard_classes'])&(np.linalg.norm(x['points_sensor_m'],axis=1)<=cfg['near_m']),device='cuda')
    if hard.any():
     soft=logits[hard].softmax(1)[:,cfg['soft_classes']].sum(1)
     loss+=cfg['unsafe_probability_weight']*(-torch.log1p(-soft.clamp(max=1-1e-6))).mean()
   assert torch.isfinite(loss);opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5.);opt.step();total+=float(loss.detach());seen+=int(valid.sum())
  row=dict(epoch=epoch+1,loss=total/len(cache),updates=len(cache),labelled_points=seen,elapsed_s=time.perf_counter()-start);hist.append(row);print(json.dumps(row),flush=True)
  torch.save(dict(point={k:v.detach().cpu() for k,v in m.state_dict().items()},epoch=epoch+1,seed=cfg['seed']),out/'heads/full/ugv.pt')
 base.save(task/('training_result_v2.json' if cfg.get('model_name')=='model_v2' else 'training_result.json'),dict(config=cfg,epochs=hist,input_hashes=bindings,validation_read_blocked=True,opened=sorted(opened),model_sha256=full.sha256_file(out/'heads/full/ugv.pt'),source_class_counts=counts.tolist()))
if __name__=='__main__':main()
