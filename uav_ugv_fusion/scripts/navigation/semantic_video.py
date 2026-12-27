"""Readable same-input point predictions, never a fabricated dense segmentation."""
import hashlib,json,time
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
CLASSES=['未知','土壤','草','碎石地','岩石','树干','叶片','枯木','落叶','水','雪','泥','灌木','小石块','围栏','道路','地表碎屑','落枝','干草','天空','车辆','路边','动物','树冠']
PALETTE=np.array([[160,160,160],[174,199,232],[255,127,14],[255,187,120],[214,39,40],[90,50,30],[152,223,138],[140,86,75],[196,156,148],[227,119,194],[247,182,210],[127,127,127],[188,189,34],[255,210,0],[219,219,141],[23,190,207],[158,218,229],[255,0,255],[100,160,60],[188,188,240],[25,51,178],[229,178,76],[204,51,178],[25,114,38]],np.uint8)

def record_semantic_frame(item,folder,out,index,stamp):
 out=Path(out);out.mkdir(exist_ok=True)
 rgb=item['decoded_rgb'].copy();pc=item['geometry']['points_camera'];k=item['k'];pred=item['probability'].argmax(1)
 uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)@k[:2,:2].T+k[:2,2]
 uv=np.rint(np.nan_to_num(uv,nan=-1e6)).astype(int)
 valid=(pc[:,2]>.1)&(uv>=0).all(1)&(uv<np.array(rgb.size)).all(1)&item['geometry']['rgb_visible']
 ids=np.flatnonzero(valid);ids=ids[np.argsort(pc[ids,2])[::-1]]
 d=ImageDraw.Draw(rgb)
 for idx in ids:
  x,y=uv[idx];d.ellipse((x-2,y-2,x+2,y+2),fill=tuple(map(int,PALETTE[pred[idx]])))
 path=out/f'{index:06d}.jpg';rgb.save(path,quality=92)
 row=dict(frame=index,simulation_s=stamp,available_wall_ns=time.time_ns(),image=path.name,
  points=len(pred),displayed_points=int(valid.sum()),class_counts=np.bincount(pred[valid],minlength=24).tolist(),
  probability_sha256=hashlib.sha256(item['probability'].tobytes()).hexdigest(),
  rgb_sha256=hashlib.sha256((Path(folder)/'Husky1_rgb.png').read_bytes()).hexdigest(),
  limit='Same input RGB/native point inference; background pixels are unclassified; no GT read')
 with (out/'frames.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')


class SemanticRecorder:
 """Bounded asynchronous RGB/prediction pairs from the actual inference input."""
 def __init__(self,out,source,max_pending=2):
  from concurrent.futures import ThreadPoolExecutor
  self.out=Path(out)/'semantic_views'/source;self.out.mkdir(parents=True,exist_ok=True)
  self.source=source;self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix=source+'_video')
  self.jobs=[];self.dropped=0;self.frames=0;self.max_pending=max_pending

 def submit(self,item,index,stamp,snapshot,context=None):
  for job in self.jobs:
   if job.done():job.result()
  self.jobs=[j for j in self.jobs if not j.done()]
  if len(self.jobs)>=self.max_pending:
   self.dropped+=1;return False
  # These CPU arrays are immutable inference outputs, owned until the job ends.
  self.jobs.append(self.pool.submit(self._write,item,index,stamp,snapshot,context))
  return True

 def _write(self,item,index,stamp,snapshot,context):
  start=time.perf_counter();rgb=item['decoded_rgb'];pc=item['geometry']['points_camera'];k=item['k']
  probability=item['probability'];pred=probability.argmax(1)
  uv=pc[:,:2]/np.maximum(pc[:,2,None],1e-9)@k[:2,:2].T+k[:2,2]
  finite=np.isfinite(uv).all(1)
  uv=np.rint(np.nan_to_num(uv,nan=-1e6,posinf=-1e6,neginf=-1e6)).astype(np.int64)
  valid=finite&(pc[:,2]>.1)&(uv>=0).all(1)&(uv<np.array(rgb.size)).all(1)&item['geometry']['rgb_visible']
  ids=np.flatnonzero(valid);ids=ids[np.argsort(pc[ids,2])[::-1]]
  width,height=752,480
  raw=rgb.convert('RGB').resize((width,height),Image.Resampling.LANCZOS);overlay=raw.copy();draw=ImageDraw.Draw(overlay)
  scale=np.array([width/rgb.width,height/rgb.height]);pixels=np.rint(uv[ids]*scale).astype(int)
  for idx,(x,y) in zip(ids,pixels):
   draw.ellipse((x-1,y-1,x+1,y+1),fill=tuple(map(int,PALETTE[pred[idx]])))
  panel=Image.new('RGB',(2*width,height));panel.paste(raw,(0,0));panel.paste(overlay,(width,0))
  path=self.out/f'{index:06d}.jpg';panel.save(path,quality=90)
  camera_name='Husky1' if self.source=='ugv' else 'Drone1'
  camera=next(c for c in snapshot['request']['cameras'] if c['name']==camera_name)
  row=dict(frame=int(index),source=self.source,simulation_s=float(stamp),
   capture_simulation_s=int(camera['pose_airlib_ns'])/1e9,
   capture_arrival_wall_ns=snapshot['arrival_wall_ns'],available_wall_ns=time.time_ns(),image=path.name,
   image_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
   rgb_pixel_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
   probability_sha256=hashlib.sha256(probability.tobytes()).hexdigest(),
   points=int(len(pred)),displayed_points=int(valid.sum()),
   class_counts=np.bincount(pred[valid],minlength=24).tolist(),
   body_position=item['body_pose'][:3,3].tolist(),context=context,
   encoding_wall_ms=(time.perf_counter()-start)*1000,
   limit='Actual per-point predictions projected only at RGB-visible native LiDAR returns. Background pixels have no prediction; RGB/LiDAR and both vehicles have separate timestamps.')
  with (self.out/'frames.jsonl').open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
  self.frames+=1

 def finish(self):
  self.pool.shutdown(wait=True)
  for job in self.jobs:job.result()
  summary=dict(source=self.source,frames=self.frames,dropped=self.dropped,max_pending=self.max_pending)
  (self.out/'recording.json').write_text(json.dumps(summary,indent=2)+'\n')
  return summary


def render_video(run,output=None):
 """Show the last available inference frames on an explicit 1x wall timeline."""
 import bisect,subprocess
 from PIL import ImageFont
 run=Path(run);output=Path(output) if output else run/'dual_semantic_review.mp4'
 cfg=json.loads((run/'config.json').read_text())
 if cfg.get('review_traversability',False):
  from traversability_video import render
  return render(run,output)
 def rows(p):return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
 streams={s:rows(run/'semantic_views'/s/'frames.jsonl') for s in ['ugv','uav']}
 controls=rows(run/'controls.jsonl')
 if not streams['ugv'] or not controls:raise ValueError('No actual ground inference frames/control records')
 result=json.loads((run/'result.json').read_text()) if (run/'result.json').exists() else {}
 if not result and (run/'failure_summary.json').exists():result=json.loads((run/'failure_summary.json').read_text())
 for rr in streams.values():rr.sort(key=lambda r:r['available_wall_ns'])
 times={s:[r['available_wall_ns'] for r in rr] for s,rr in streams.items()}
 ct=[r['wall_ns'] for r in controls];start=ct[0];end=ct[-1]
 fps=5;width=1504;height=1200
 fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
 font=ImageFont.truetype(fontpath,23);small=ImageFont.truetype(fontpath,20);large=ImageFont.truetype(fontpath,34)
 backdrop=Image.new('RGB',(width,height),'#131d29');legend=ImageDraw.Draw(backdrop)
 for k,name in enumerate(CLASSES):
  x=12+(k%8)*187;y=1110+(k//8)*28
  legend.rectangle((x,y+5,x+14,y+19),fill=tuple(map(int,PALETTE[k])))
  legend.text((x+20,y),name,font=small,fill='white')
 benchmark=json.loads((run/'flight_benchmark.json').read_text()) if (run/'flight_benchmark.json').exists() else None
 goal_total=result.get('goals_total',len(cfg.get('goals_world_xyz_m',[])))
 command=['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{width}x{height}','-r',str(fps),'-i','-',
  '-an','-c:v','libx264','-threads','3','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(output)]
 process=subprocess.Popen(command,stdin=subprocess.PIPE,stderr=(run/'semantic_encode.log').open('w'))
 cache={};used={s:set() for s in streams};ages={s:[] for s in streams};n=int(np.ceil((end-start)/1e9*fps))+1
 keyframes={0:'start',n//2:'middle',max(0,n-2):'end'}
 try:
  for i in range(n+2*fps):
   wall=min(end,start+int(i/fps*1e9));elapsed=(wall-start)/1e9
   canvas=backdrop.copy();d=ImageDraw.Draw(canvas)
   control=controls[max(0,bisect.bisect_right(ct,wall)-1)];decision=control.get('ground_decision',{})
   d.text((14,4),f"{cfg.get('run_label',run.name)}  |  实际运行 {elapsed:.1f} 秒  |  1×墙钟，低频采样保持",font=font,fill='white')
   forward=(control.get('coordination') or {}).get('forward_scout',{})
   lead=forward.get('mission_axis_air_lead_m');lead_text='—' if lead is None else f'{lead:.2f} m'
   air_speed=float(np.linalg.norm((control.get('air_velocity') or [0.,0.])[:2]))
   air=control.get('air');ground=control.get('ground')
   proximity=''
   if air is not None and ground is not None and not cfg.get('ground_only'):
    offset=np.asarray(air)-np.asarray(ground)
    proximity=f'  |  距车 {np.linalg.norm(offset):.1f} m  |  比车高 {-offset[2]:.1f} m'
   mode='UAV 30米飞行专项，小车静止' if benchmark is not None else f"目标 {min(control.get('goal_index',0)+1,goal_total)}/{goal_total}"
   d.text((14,37),f"{mode}  |  UGV {control['ground_speed_m_s']:.2f} m/s  |  UAV {air_speed:.2f} m/s  |  UAV领先 {lead_text}{proximity}",font=small,fill='#cbd9eb')
   for s,y,title in [('ugv',104,'UGV 地面相机'),('uav',624,'UAV 空中相机')]:
    idx=bisect.bisect_right(times[s],wall)-1
    if idx<0:
     label='单车对照，未启动UAV' if s=='uav' and cfg.get('ground_only') else '等待实际观测和语义推理'
     d.text((20,y+180),label,font=large,fill='#abb8cc');age=None
    else:
     r=streams[s][idx];key=(s,idx)
     if cache.get(s,(None,None))[0]!=idx:cache[s]=(idx,Image.open(run/'semantic_views'/s/r['image']).convert('RGB'))
     canvas.paste(cache[s][1],(0,y));used[s].add(idx)
     age=max(0.,(wall-r['capture_arrival_wall_ns'])/1e9);ages[s].append(age)
    label=title+'：原始RGB'
    if idx>=0:label+=f"  帧{r['frame']}  画面龄{age:.1f}s  采集仿真时刻{r['capture_simulation_s']:.2f}s"
    d.text((12,y-31),label,font=small,fill='white')
    caption='同帧语义预测点；其余像素为原图'
    if s=='uav' and idx>=0:
     request=(r.get('context') or {}).get('task',{}).get('rescue_request',{})
     if request.get('active'):caption+='  无路请求 '+request['id']
    d.text((765,y-31),caption,font=small,fill='#9ee5bc')
   if i>=n:
    d.rectangle((100,420,1404,610),fill='#172b43')
    d.text((130,440),'日志结果卡（静态2秒）',font=large,fill='white')
    outcome=f"实际到达 {result.get('goals_reached','?')}/{result.get('goals_total','?')}   状态 {result.get('status','中断')}   {result.get('controller_error') or ''}"
    if benchmark is not None:outcome='UAV专项：'+('到点并停车' if benchmark.get('completed') else '截止时未完成到点停车')
    d.text((130,495),outcome,font=font,fill='white')
    d.text((130,540),'两端相机异步更新；画面保持到下一次实际观测，不补画运动。',font=font,fill='#cbd9eb')
   process.stdin.write(canvas.tobytes())
   if i in keyframes:canvas.save(run/f'semantic_review_{keyframes[i]}.jpg',quality=90)
  process.stdin.close();code=process.wait()
  if code:raise RuntimeError('Video encoder exited '+str(code))
 except BaseException:
  process.stdin.close();process.wait();raise
 checks=dict(path=str(output),sha256=hashlib.sha256(output.read_bytes()).hexdigest(),bytes=output.stat().st_size,
  renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
  start_wall_ns=start,end_wall_ns=end,playback_rate=1.,sampling_presentation_fps=fps,static_result_card_s=2.,
  streams={s:dict(actual_frames=len(rr),displayed_frames=len(used[s]),age_p50_s=float(np.median(ages[s])) if ages[s] else None,
   max_age_s=max(ages[s]) if ages[s] else None) for s,rr in streams.items()},
  future_frame_displayed=False,ground_truth_pixels_used=False)
 decode=subprocess.run(['ffmpeg','-v','error','-i',str(output),'-f','null','-'],capture_output=True,text=True)
 checks.update(full_decode_exit_code=decode.returncode,decode_errors=decode.stderr)
 (run/'semantic_video.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n')
 if decode.returncode:raise RuntimeError('Video decode failed')
 return checks


if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('run',type=Path);a=ap.parse_args()
 print(json.dumps(render_video(a.run),ensure_ascii=False))
