#!/usr/bin/env python3
"""Actual UE frames beside the exact cost grid used by the recorded controller."""
import argparse
import bisect
import json
from pathlib import Path
import subprocess
import shutil
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation


def annotate_goal(source, camera, origin, goal, number, fov, vehicle_position):
    """Offline only; true source camera pose, NED +X forward/+Y right/+Z down."""
    image=source.convert('RGB').copy();draw=ImageDraw.Draw(image)
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',32)
    position=np.array([camera['camera_position'][k] for k in ['x_val','y_val','z_val']])+origin
    q=[camera['camera_orientation'][k] for k in ['x_val','y_val','z_val','w_val']]
    delta=Rotation.from_quat(q).as_matrix().T@(goal-position)
    focal=image.width/(2*np.tan(np.deg2rad(fov)/2));pixel=None
    if delta[0]>.01:pixel=np.array([(image.width-1)/2+focal*delta[1]/delta[0],(image.height-1)/2+focal*delta[2]/delta[0]])
    inside=pixel is not None and 0<=pixel[0]<image.width and 0<=pixel[1]<image.height
    distance=float(np.linalg.norm(goal[:2]-np.asarray(vehicle_position)[:2]));bearing=float(np.rad2deg(np.arctan2(delta[1],delta[0])))
    if inside:
        x,y=map(float,pixel);color='#ffe04a'
        draw.ellipse((x-15,y-15,x+15,y+15),outline=color,width=4)
        draw.line((x-25,y,x+25,y),fill=color,width=3);draw.line((x,y-25,x,y+25),fill=color,width=3)
        label=f'目标{number} · 距车约{distance:.1f}m'
        lx=min(max(8,x+24),image.width-430);ly=min(max(60,y-54),image.height-48)
        box=draw.textbbox((lx,ly),label,font=font);draw.rectangle(box,fill='#111827');draw.text((lx,ly),label,font=font,fill=color)
        status='in_frame'
    else:status='behind_camera' if delta[0]<=.01 else 'outside_frame'
    caption=(f'导航目标{number}投影 · 遮挡未判定' if inside else f'目标{number}在视野外 · 方位{bearing:+.0f}° · 距车约{distance:.1f}m')
    draw.rectangle((8,8,min(image.width-8,850),54),fill='#111827');draw.text((16,8),caption,font=font,fill='#ffe04a')
    return image,dict(status=status,pixel=None if pixel is None else pixel.tolist(),camera_forward_m=float(delta[0]),
        camera_timestamp=camera['time_stamp'],goal_world_ned=goal.tolist(),goal_number=number,vehicle_distance_m=distance,occlusion='not_checked')


def readlines(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()]


def main():
    p=argparse.ArgumentParser();p.add_argument('run',type=Path)
    p.add_argument('--allow-incomplete',action='store_true',help='Label partial runs explicitly; never synthesize a completed result file')
    a=p.parse_args();root=a.run.resolve()
    controls=readlines(root/'controls.jsonl');images=readlines(root/'overview_frames/timestamps.jsonl')
    publications=readlines(root/'navigation_trace/publications.jsonl')
    versions={v['version']:v for v in publications}
    goal_record=json.loads((root/'goals.json').read_text());goals=np.asarray(goal_record['goals_world_xy'])
    goal_xyz=goal_record.get('goals_world_xyz')
    goal_xyz=None if goal_xyz is None else np.asarray(goal_xyz)
    cfg=json.loads((root/'config.json').read_text())
    settings=json.loads(Path(cfg['engine_settings']).read_text())
    camera_origin=np.asarray(json.loads((root/'origins.json').read_text())['Husky1'])/100*[1,1,-1]
    semantic_rows=readlines(root/'semantic_fov/frames.jsonl') if (root/'semantic_fov/frames.jsonl').exists() else []
    semantic_times=[r['available_wall_ns'] for r in semantic_rows]
    if semantic_rows:
        from semantic_video import CLASSES,PALETTE
    if (root/'result.json').exists():
        result=json.loads((root/'result.json').read_text())
    elif a.allow_incomplete:
        failure=json.loads((root/'failure.json').read_text()) if (root/'failure.json').exists() else {}
        result=dict(incomplete=True,goals_reached=max((c['goal_index'] for c in controls),default=0),
                    controller_error=failure.get('error','运行中断，缺少最终结果'))
    else:
        raise RuntimeError('Missing final result; use --allow-incomplete to render clearly labelled partial evidence')
    display_name={'origin':'原点','south':'南侧6米'}.get(root.parent.name,root.parent.name)
    display_name+=' · '+{'autonomous':'自主选视点','fixed4_follow':'固定伴飞','legacy':'旧代价规则','terrain_v2':'新代价规则'}.get(root.name,root.name)
    if 'failed_control' in root.parts:display_name+=' · 首轮碰撞'
    stamps=[v['wall_ns'] for v in controls];t0=stamps[0]
    simulation_stamps=[v['simulation_s'] for v in controls]
    assert all(a<=b for a,b in zip(simulation_stamps,simulation_stamps[1:]))
    fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
    font=ImageFont.truetype(fontpath,19);small=ImageFont.truetype(fontpath,16);title=ImageFont.truetype(fontpath,25)
    tmp=Path(tempfile.mkdtemp(prefix='review_frames_',dir=root))
    cached={};timeline=[];rows=[]
    reasons=dict(path_tracking='沿规划路径行驶',no_path='当前代价图无路径',stale_map='本车地图过期',
                 turn_or_hold='转向或保持',no_clear_command='当前动作预测不通行',waiting_for_map='等待本车首张地图',
                 unsafe_braking_path='实测运动的制动轨迹不通行',goals_completed='全部目标完成',
                 new_collision='检测到新碰撞',mission_stopped='运行结束，尚未完成全部目标')
    for i,row in enumerate(images):
        ci=bisect.bisect_right(stamps,row.get('request_start_wall_ns',row['wall_ns']))-1
        camera_times=[v['time_stamp']/1e9 for v in row.get('cameras',{}).values() if v.get('time_stamp')]
        image_simulation_s=min(camera_times) if camera_times else None
        if image_simulation_s is not None:
            # AirSim time can pause during same-state capture while wall time
            # continues. Match the actual camera timestamp as well as request
            # wall time, so a returned older image never receives future control.
            ci=min(ci,bisect.bisect_right(simulation_stamps,image_simulation_s)-1)
        if ci<0:continue
        c=controls[ci];version=c.get('navigation_version')
        if version not in versions:
            meta=dict(goal_index=min(c['goal_index'],len(goals)-1))
            data=dict(cost=np.full((200,200),4.),cell=cfg['ground']['grid_m'],origin=np.asarray(c['ground'][:2])-25,
                observed_ground=np.zeros((200,200),bool),blocked=np.zeros((200,200),bool),
                goal=goals[meta['goal_index']],path=np.empty((0,2)))
        else:
            meta=versions[version]
            assert meta['published_wall_ns']<=c['wall_ns']<=row['wall_ns']
            if version not in cached:
                with np.load(root/'navigation_trace'/meta['grid_file']) as z:cached={version:{k:z[k] for k in z.files}}
            data=cached[version]
        cost=data['cost'];cell=float(data['cell']);origin=data['origin']
        canvas=Image.new('RGB',(1920,1440 if semantic_rows else 1080),'#f8fafc');d=ImageDraw.Draw(canvas)
        d.text((24,16),display_name+' | 真实 UE 与控制代价地图 · 1×墙钟',font=title,fill='#0f172a')
        projections={};active_goal=min(c['goal_index'],len(goals)-1)
        def label_source(source,name):
            if goal_xyz is None or name not in row.get('cameras',{}):return source.convert('RGB')
            fov=next(v['FOV_Degrees'] for v in settings['Vehicles']['Husky1']['Cameras'][name]['CaptureSettings'] if v['ImageType']==0)
            labelled,meta=annotate_goal(source,row['cameras'][name],camera_origin,goal_xyz[active_goal],active_goal+1,fov,c['ground'])
            projections[name]=meta;return labelled
        with Image.open(root/'overview_frames'/f"{row['frame']:06d}.png") as source:
            # Overview already overwrote its first 56 pixels with an old
            # diagnostic banner. Remove only that banner; recorded scene pixels
            # remain unchanged and corrected status is shown below the image.
            source=label_source(source,'fpv').crop((0,row.get('banner_pixels',56),source.width,source.height))
            source.thumbnail((940,340));canvas.paste(source,(16,92))
        d.text((24,58),'全局伴随视角（真实 UE）',font=font,fill='#0f172a')
        fov=root/'overview_frames'/f"{row['frame']:06d}_fov.png"
        if fov.exists():
            with Image.open(fov) as source:
                source=label_source(source,'front_center');source.thumbnail((940,360));canvas.paste(source,(16,478))
            d.text((24,444),'小车任务相机 FOV · front_center（真实 UE）',font=font,fill='#0f172a')
        else:
            d.text((24,480),'本次未录制任务相机 FOV',font=font,fill='#9f1239')
        semantic=None
        if semantic_rows:
            si=bisect.bisect_right(semantic_times,row.get('request_start_wall_ns',row['wall_ns']))-1
            while si>=0 and image_simulation_s is not None and semantic_rows[si]['simulation_s']>image_simulation_s:si-=1
            if si>=0:
                semantic=semantic_rows[si]
                with Image.open(root/'semantic_fov'/semantic['image']) as source:
                    source=source.convert('RGB');source.thumbnail((940,360));canvas.paste(source,(16,930))
                age=0. if image_simulation_s is None else image_simulation_s-semantic['simulation_s']
                d.text((24,895),f"小车逐点语义 · 同输入画面 #{semantic['frame']} · 观测年龄 {age:.2f}s",font=font,fill='#0f172a')
                d.text((24,1304),'彩色点为预测；背景像素未分类。此面板为语义源帧，不叠加到实时FOV。',font=font,fill='#0f172a')
                for j,k in enumerate(range(24)):
                    x=24+(j%8)*116;y=1342+(j//8)*28
                    d.rectangle((x,y,x+16,y+16),fill=tuple(map(int,PALETTE[k])))
                    d.text((x+22,y-5),CLASSES[k],font=small,fill='#0f172a')
            else:d.text((24,930),'等待第一份已完成的小车语义预测',font=font,fill='#9f1239')
        g=np.asarray(c['ground'][:2]);goal=data['goal'];path=data['path']
        # Fixed world orientation, local window containing car and active goal.
        midpoint=(g+goal)/2;span=max(20.,float(np.max(np.abs(goal-g)))+10.)
        lo=midpoint-span/2;hi=midpoint+span/2
        x0,y0,size=1040,72,800
        def xy(q):
            return (int(round(x0+(q[0]-lo[0])/span*size)),int(round(y0+size-(q[1]-lo[1])/span*size)))
        # Pixel-center sampling of the exact grid, with no interpolation across
        # blocked/unknown boundaries. Red is raw hard geometry; dark is inflation.
        xx=lo[0]+(np.arange(size)+.5)*span/size
        yy=hi[1]-(np.arange(size)+.5)*span/size
        ix=np.floor((xx-origin[0])/cell).astype(int);iy=np.floor((yy-origin[1])/cell).astype(int)
        valid=(ix[None,:]>=0)&(ix[None,:]<cost.shape[0])&(iy[:,None]>=0)&(iy[:,None]<cost.shape[1])
        xxidx=np.clip(ix,0,cost.shape[0]-1)[None,:];yyidx=np.clip(iy,0,cost.shape[1]-1)[:,None]
        cc=cost[xxidx,yyidx];known=data['observed_ground'][xxidx,yyidx];blocked=data['blocked'][xxidx,yyidx]
        interpolated=data.get('interpolated_ground',np.zeros_like(cost,bool))[xxidx,yyidx]
        color=np.zeros((size,size,3),np.uint8);color[:]=[210,216,224]
        level=np.clip((np.nan_to_num(cc,posinf=5)-1)/4,0,1)
        shades=np.stack([120+120*level,210-40*level,145-80*level],axis=-1).astype(np.uint8)
        color[known]=shades[known];color[interpolated]=((shades[interpolated].astype(float)+np.array([120,210,220]))/2).astype(np.uint8)
        color[~np.isfinite(cc)]=[50,60,75];color[blocked]=[211,70,66];color[~valid]=[237,240,244]
        canvas.paste(Image.fromarray(color),(x0,y0));d=ImageDraw.Draw(canvas)
        for value in np.arange(np.ceil(lo[0]/5)*5,hi[0],5):
            px,_=xy([value,lo[1]]);d.line((px,y0,px,y0+size),fill='#a5adb5',width=1)
            d.text((px-10,y0+size+2),f'{value:.0f}',font=small,fill='#334155')
        for value in np.arange(np.ceil(lo[1]/5)*5,hi[1],5):
            _,py=xy([lo[0],value]);d.line((x0,py,x0+size,py),fill='#a5adb5',width=1)
            d.text((x0-43,py-8),f'{value:.0f}',font=small,fill='#334155')
        overlay=Image.new('RGBA',(size,size),(0,0,0,0));od=ImageDraw.Draw(overlay)
        def localxy(q):
            px,py=xy(q);return px-x0,py-y0
        trajectory=[localxy(r['ground']) for r in controls[max(0,ci-250):ci+1]]
        if len(trajectory)>1:od.line(trajectory,fill='#64748b',width=2)
        if len(path)>1:od.line([localxy(q) for q in path],fill='#1d4ed8',width=4)
        canvas.paste(overlay,(x0,y0),overlay);d=ImageDraw.Draw(canvas)
        for j,gg in enumerate(goals):
            px,py=xy(gg)
            if x0<=px<=x0+size and y0<=py<=y0+size:
                active=j==meta['goal_index'];radius=cfg['goal_tolerance_m']/span*size
                d.ellipse((px-radius,py-radius,px+radius,py+radius),outline='#be123c' if active else '#a16207',width=2)
                d.line((px-7,py-7,px+7,py+7),fill='#be123c',width=3)
                d.line((px+7,py-7,px-7,py+7),fill='#be123c',width=3)
                d.text((px+10,py-25),f'目标{j+1}',font=small,fill='#881337')
        yaw=c['ground_yaw'];forward=np.array([np.cos(yaw),np.sin(yaw)]);side=np.array([-forward[1],forward[0]])
        d.polygon([xy(g+forward*.7),xy(g-forward*.5+side*.45),xy(g-forward*.5-side*.45)],fill='#0ea5e9',outline='black')
        target=c.get('ground_decision',{}).get('target')
        if target is not None:
            px,py=xy(target);d.ellipse((px-5,py-5,px+5,py+5),outline='#7c3aed',width=3)
            d.line([xy(g),xy(target)],fill='#7c3aed',width=1)
        ax,ay=xy(c['air']) if c.get('air') is not None else (-1,-1)
        if c.get('air') is not None and x0<=ax<=x0+size and y0<=ay<=y0+size:
            d.ellipse((ax-5,ay-5,ax+5,ay+5),fill='#f59e0b',outline='black')
        elapsed=(row['wall_ns']-t0)/1e9;raw_reason=c.get('ground_decision',{}).get('reason','unknown')
        reason=raw_reason
        # Some legacy records label a zero-speed turn as path_tracking, and
        # bounded-run shutdown as goals_completed. Preserve raw fields, explain
        # them using the recorded command and independently counted goals.
        if raw_reason=='path_tracking' and c['desired_v']<.04 and abs(c['desired_w'])>=.05:
            reason='turn_or_hold'
        if raw_reason=='goals_completed' and result['goals_reached']<len(goals):
            reason='达到运行时限'
        final_status='运行中断/失败，缺少完整结果' if result.get('incomplete') else result.get('controller_error') or ('全部目标完成' if result['goals_reached']==len(goals) else '达到运行时限')
        result_label='退出前记录' if result.get('incomplete') else '事后结果'
        d.text((24,844),f"{result_label}：到达 {result['goals_reached']}/{len(goals)} 个目标；{final_status}",
               font=small,fill='#9f1239' if result.get('controller_error') else '#334155')
        video_elapsed=(row['wall_ns']-(rows[0]['wall_ns'] if rows else row['wall_ns']))/1e9
        grid_age=None if c['map_stamp'] is None else c['simulation_s']-c['map_stamp']
        back=max(0,bisect.bisect_left(stamps,c['wall_ns']-2_000_000_000))
        wall_interval=(c['wall_ns']-controls[back]['wall_ns'])/1e9
        displacement=sum(np.linalg.norm(np.asarray(b['ground'][:2])-a['ground'][:2]) for a,b in zip(controls[back:ci],controls[back+1:ci+1]))
        effective_speed=displacement/max(wall_interval,1e-6)
        lag = c.get('signed_lag_m')
        if c.get('ground_only'):
            formation = '单车'
        elif lag is None:
            formation = '等待首条飞机位置'
        else:
            formation = f'机体相对车头落后 {lag:+.2f} m'
        info=[
            f"视频 {video_elapsed:.1f}s · 车体速度 {c['ground_speed_m_s']:.2f} / 墙钟行进 {effective_speed:.2f} m/s",
            f"车辆决策：{reasons.get(reason,reason)} · 期望速度 {c['desired_v']:.2f} m/s",
            f"目标距离 {np.linalg.norm(g-goal):.2f} m · {formation}",
            '等待首张本车地图' if grid_age is None else f"使用地图版本 {version} · 传感器年龄 {grid_age:.2f} s",
            (f"相机与控制模拟时差 {(image_simulation_s-c['simulation_s'])*1000:.0f} ms；返回墙钟差 {(row['wall_ns']-c['wall_ns'])/1e6:.0f} ms"
             if image_simulation_s is not None else f"画面与最近控制记录差 {(row['wall_ns']-c['wall_ns'])/1e6:.0f} ms"),
            "蓝线：本次实际使用的规划路径；紫点：控制器前视点",
            "蓝色三角：车体及朝向；橙点：飞机；目标圆：1 m 到达容差",
            "红色：判为硬障碍；深灰：规划障碍膨胀；灰色：未知",
            "绿→黄：观测代价；浅青绿：近邻地面推估。未知不等于安全。",
            "地图来自预测与几何估计，并非独立世界真值。"]
        for j,text in enumerate(info):
            location=((1040,900+j*25) if semantic_rows else (24,882+j*25)) if j<7 else (1040,1100+(j-7)*30) if semantic_rows else (1040,925+(j-7)*30)
            d.text(location,text,font=font,fill='#0f172a')
        d.text((1040,46),'世界 NED：X 向右，Y 向上 · 单位 m',font=small,fill='#334155')
        d.text((1040,1260 if semantic_rows else 1020),'车体按记录更新；蓝线路径按实际发布更新。',font=small,fill='#334155')
        d.text((1040,1288 if semantic_rows else 1048),f"转向指令 {c['desired_w']:+.2f} / 实测 {c.get('ground_yaw_rate',0):+.2f} rad/s",
               font=small,fill='#334155')
        output=tmp/f'{len(rows):06d}.png'
        rows.append(dict(frame=len(rows),wall_ns=row['wall_ns'],control_index=ci,version=version,
                         elapsed_s=elapsed,video_elapsed_s=video_elapsed,reason=reason,raw_reason=raw_reason,grid_age_s=grid_age,
                         visual_control_delta_ms=(row['wall_ns']-c['wall_ns'])/1e6,
                         cameras=row.get('cameras'),request_start_wall_ns=row.get('request_start_wall_ns'),fov_present=fov.exists()))
        rows[-1]['camera_control_simulation_delta_ms']=None if image_simulation_s is None else (image_simulation_s-c['simulation_s'])*1000
        rows[-1]['semantic']=semantic
        rows[-1]['goal_projection']=projections
        if semantic_rows:
            state='优先追赶；补盲暂停' if c.get('catchup',{}).get('active') else '自主补盲'
            d.text((1040,1335),f"飞机：{state}；车体倾角 {c.get('ground_tilt_deg',0):.1f}°",font=font,fill='#0f172a')
        canvas.save(output)
    if not rows:raise RuntimeError('No synchronized video frames')
    listing=tmp/'concat.txt';lines=[]
    for i,r in enumerate(rows):
        duration=(rows[i+1]['wall_ns']-r['wall_ns'])/1e9 if i+1<len(rows) else .5
        lines.extend([f"file '{tmp/f'{i:06d}.png'}'",f'duration {duration:.6f}'])
    lines.append(f"file '{tmp/f'{len(rows)-1:06d}.png'}'")
    listing.write_text('\n'.join(lines)+'\n')
    command=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','concat','-safe','0','-i',str(listing),
             '-vf','fps=25','-c:v','libx264','-threads','4','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(root/'navigation_review.mp4')]
    subprocess.run(command,check=True)
    for name,idx in [('start',0),('middle',len(rows)//2),('end',len(rows)-1)]:
        (root/f'review_{name}.png').write_bytes((tmp/f'{idx:06d}.png').read_bytes())
    (root/'review_timeline.json').write_text(json.dumps(rows,indent=2)+'\n')
    (root/'review_video.json').write_text(json.dumps(dict(command=command,frames=len(rows),playback=1,incomplete_run=bool(result.get('incomplete')),
        publication_used='actual controller navigation_version; never future map',
        source_banner='native source images; legacy banner removed only when metadata does not declare banner_pixels=0',
        fov_frames=sum(r['fov_present'] for r in rows),
        duration_s=(rows[-1]['wall_ns']-rows[0]['wall_ns'])/1e9,
        max_control_delta_ms=max(r['visual_control_delta_ms'] for r in rows),
        limits=['sampled UE frames; repeated frames follow original wall intervals','same-host wall timestamps; render readback delay remains','prediction map is not ground truth']),indent=2)+'\n')
    shutil.rmtree(tmp)
    print(root/'navigation_review.mp4')


if __name__=='__main__':main()
