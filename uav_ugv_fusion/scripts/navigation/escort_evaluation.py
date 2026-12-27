"""Ordered full-quality evaluation off the control/perception critical path.

The worker owns separate maps and archives. No labels or evaluation state flow
back to navigation. A bounded queue applies backpressure instead of dropping
samples. All submitted jobs are drained before a run can report completion.
"""
import hashlib
import json
from pathlib import Path
import queue
import threading
import time
import numpy as np
from escort_perception import score_labels, decode_evaluation_arrays
from label_render_snapshot import decode_folder
from run_escort_mapping import reference, brief
import run_resampled_full_pipeline as base
from uav_ugv_fusion.surface_batch import BatchSurfaceReceiver
from uav_ugv_fusion.surface_archive import TiledSurfaceArchive
from uav_ugv_fusion.recording import sha256_file
save=base.save


class EvaluationWorker(threading.Thread):
    def __init__(self,cfg,mc,out):
        super().__init__(daemon=True)
        self.cfg,self.mc,self.out=cfg,mc,Path(out)
        self.jobs=queue.Queue(maxsize=2);self.results={};self.error=None
        self.sums={mode:{s:np.zeros((24,24),np.int64) for s in ['all','geometric_blind','semantic_demand']}
                   for mode in ['UGV only','RoMa cooperative','GT same availability']}

    def submit(self,job):
        tick=time.perf_counter()
        while True:
            if self.error:raise RuntimeError('Evaluation worker failed: '+self.error)
            try:self.jobs.put(job,timeout=.05);break
            except queue.Full:pass
        return (time.perf_counter()-tick)*1000

    def finish(self):
        self.submit(None);self.join()
        if self.error:raise RuntimeError('Evaluation worker failed: '+self.error)

    def run(self):
        try:
            cfg,mc,out,sums=self.cfg,self.mc,self.out,self.sums
            maps={n:BatchSurfaceReceiver(mc['surface_library'],mc['map_capacity']) for n in sums}
            archives={n:TiledSurfaceArchive(mc['surface_library'],out/'archive_cache'/n)
                      for n in ['UGV only','RoMa cooperative']} if cfg.get('persistent_archive',False) else {}
            while True:
                job=self.jobs.get()
                if job is None:break
                i,now,outputs,received,ids,placed,reg,folder,observations=job
                g,u=outputs['ugv'],outputs['uav'];scout=bool(cfg.get('scout'));timing={}
                tick=time.perf_counter()
                for name,m in maps.items():
                    m.ingest(g['world'],g['probability'],0,i,now)
                    if name!='UGV only' and reg['accepted']:
                        xyz=placed if name=='RoMa cooperative' else u['world'][ids]
                        m.ingest(xyz,received['probability'],1,i,now)
                if archives:
                    ground_observation=(g['world'],g['probability'],0,i,now)
                    archives['UGV only'].ingest_many([ground_observation],now)
                    archive_observations=[ground_observation]
                    if reg['accepted']:archive_observations.append((placed,received['probability'],1,i,now))
                    archives['RoMa cooperative'].ingest_many(archive_observations,now)
                archive_storage={n:m.storage(now) for n,m in archives.items()}
                timing['evaluation_shadow_maps_ms']=(time.perf_counter()-tick)*1000
                evaluation_start=time.perf_counter()
                if cfg.get('memory_evaluation_decode',False):
                    labeldir,label_report=decode_evaluation_arrays(folder)
                    label_exit=0 if label_report['accepted'] else 2
                    save(out/'labels'/f'{i:06d}'/'report.json',label_report)
                else:
                    labeldir=out/'labels'/f'{i:06d}';label_exit=decode_folder(folder,labeldir)
                timing['gt_decode_ms']=(time.perf_counter()-evaluation_start)*1000
                truth=score_labels(outputs,labeldir);geometry={s:dict(world=outputs[s]['world']) for s in outputs}
                if cfg.get('record_stop_review',False):
                    review=out/'stop_review_cache';review.mkdir(exist_ok=True)
                    data={}
                    for source,item in outputs.items():
                        for key in ['world','probability','camera_pose','body_pose','k']:
                            data[source+'_'+key]=item[key]
                        data[source+'_truth']=truth[source]
                        data[source+'_points_camera']=item['geometry']['points_camera']
                        data[source+'_rgb_visible']=item['geometry']['rgb_visible']
                    data.update(stamp=now,frame=i,gate=label_exit==0,transmitted_ids=ids,
                                accepted=reg['accepted'])
                    np.savez(review/f'{i:06d}.npz',**data)
                keys,labels,blind=reference(geometry,truth)
                if scout:
                    # Temporary numeric evidence for common-reference evaluation after ALL arms.
                    # No future/cross-arm reference is read in this control loop.
                    np.savez(out/'evaluation_cache'/f'{i:06d}.npz',keys=keys,labels=labels,blind=blind,
                        ugv_world=g['world'],ugv_probability=g['probability'],uav_world=u['world'][ids],
                        uav_placed=placed if reg['accepted'] else np.empty((0,3)),
                        uav_probability=received['probability'] if reg['accepted'] else np.empty((0,24)),
                        ground=g['body_pose'][:3,3],stamp=now,accepted=reg['accepted'],gate=label_exit==0)
                gp,gfound=maps['UGV only'].query(keys,now)
                entropy=-np.sum(gp*np.log(np.maximum(gp,1e-12)),axis=1)/np.log(24)
                demand=(labels>0)&(~gfound|(entropy>mc['demand_entropy']))
                scores={};predictions={}
                for name,m in maps.items():
                    pp,_=m.query(keys,now);pred=pp.argmax(1);predictions[name]=pred;scores[name]={}
                    for subset,mask in [('all',labels>0),('geometric_blind',blind),('semantic_demand',demand)]:
                        matrix=base.cm(labels,pred,mask&(labels>0));sums[name][subset]+=matrix;scores[name][subset]=brief(base.summary(matrix))
                predg,predu=predictions['UGV only'],predictions['RoMa cooperative'];valid=labels>0
                transition=dict(unknown_to_correct=int((valid&(predg==0)&(predu==labels)).sum()),
                    unknown_to_wrong=int((valid&(predg==0)&(predu!=0)&(predu!=labels)).sum()),
                    wrong_to_correct=int((valid&(predg!=0)&(predg!=labels)&(predu==labels)).sum()),
                    correct_to_wrong=int((valid&(predg==labels)&(predu!=labels)&(predu!=0)).sum()))
                if reg['accepted']:
                    gt=np.linalg.inv(g['body_pose'])@u['body_pose'];fit=np.asarray(reg['candidate_t_ugv_body_uav_body'])
                    relative=fit[:3,:3]@gt[:3,:3].T
                    reg['translation_error_m']=float(np.linalg.norm(fit[:3,3]-gt[:3,3]))
                    reg['rotation_error_deg']=float(np.degrees(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1))))
                timing['evaluation_total_ms']=(time.perf_counter()-evaluation_start)*1000
                self.results[i]=dict(archive_storage=archive_storage,labels_gate_exit=label_exit,
                    scores=scores,transitions=transition,registration=reg,evaluation_timing=timing,
                    native_input_hashes={n:dict(
                        xyz_float32_sha256=hashlib.sha256(np.asarray(v['lidar']['point_cloud'],np.float32).tobytes()).hexdigest(),
                        acquisition_sha256=hashlib.sha256(json.dumps(v['lidar_acquisition'],sort_keys=True).encode()).hexdigest(),
                        columns=v['lidar_acquisition']['observed_columns'],rays=len(v['lidar']['point_cloud'])//3)
                        for n,v in observations.items()},
                    input_hashes={str(p.relative_to(out)):sha256_file(p) for p in folder.iterdir() if p.is_file()})
            for m in archives.values():m.flush()
        except Exception as exc:
            self.error=repr(exc)
