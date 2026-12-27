#!/usr/bin/env python3
"""Reacquire original camera-time spatial trajectories as paused native snapshots.

Original recordings are read-only. No controls, dynamics, historical wind, IMU,
rolling scanner, or timing replay is implied. Uses the native SurfaceLidar kernel.
"""
import argparse, copy, hashlib, json, shutil, socket, subprocess, sys, time, uuid
from pathlib import Path
import msgpack
import numpy as np
from scipy.spatial.transform import Rotation
from teleop.rpc import RPC
from teleop.live_labels import context, prepare
from teleop.recording import camera_capture_metadata
from label_render_snapshot import decode_folder
from uav_ugv_fusion.engine_process import stop_engine
from streamed_rock_reference import command as rocks, seal as rock_seal
from controlled_scene import command
from uav_ugv_fusion.collection_contract import verify_semantic_baseline
from uav_ugv_fusion.run_binding import sha256

ROOT=Path(__file__).resolve().parents[2]
MAP='/Game/HerculesResearch/Maps/RuralAustralia_Hero'
NAMES=('Husky1','Drone1')
SETTINGS=ROOT/'configs/lidar_surface_settings_v1_20261008.json'
ENGINE=None

def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.part')
    tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(p)

def wait_json(p,seconds=300):
    end=time.monotonic()+seconds
    while not Path(p).exists():
        if ENGINE is not None and ENGINE.poll() is not None:raise RuntimeError('Simulator exited before committing '+str(p))
        if time.monotonic()>end:raise TimeoutError(str(p))
        time.sleep(.03)
    return json.loads(Path(p).read_text())

def error(a,b):
    q=np.asarray(a['quaternion_xyzw']);r=np.asarray(b['quaternion_xyzw'])
    return dict(position_m=float(np.linalg.norm(np.asarray(a['position_cm'])-b['position_cm'])/100),
                angle_deg=float((Rotation.from_quat(q).inv()*Rotation.from_quat(r)).magnitude()*180/np.pi))

def good(e):return e['position_m']<=.001 and e['angle_deg']<=.01

def extract(out):
    out.mkdir(parents=True,exist_ok=False)
    contract=json.loads((ROOT/'configs/training_semantic_sim_v3_20260930.json').read_text())
    cleaned=json.loads((ROOT/'assets/manual_training/dataset/cleaning.json').read_text())
    routes=[];files=[]
    for g,s in zip(contract['sessions'],cleaned['sessions']):
        assert g['session']==s['session'];source=Path(s['source']);cal=json.loads((source/'calibration.json').read_text())
        assert cal['map']==MAP
        frames=[]
        for p in sorted(source.glob('[0-9]'*6+'.msgpack')):
            packet=msgpack.unpackb(p.read_bytes(),raw=False)
            snap_path=source/'render'/p.stem/'snapshot.json';snap=json.loads(snap_path.read_text())
            assert snap['complete'] and snap['world_package']==MAP
            cameras={c['name']:c for c in snap['request']['cameras']};poses={}
            for n in NAMES:
                body=packet[n]['camera_capture']['ue_world_vehicle_pose_gt']
                assert np.isfinite(body['position_cm']+body['quaternion_xyzw']).all()
                assert abs(np.linalg.norm(body['quaternion_xyzw'])-1)<1e-5
                b=dict(position_cm=cameras[n]['vehicle_position_cm'],quaternion_xyzw=cameras[n]['vehicle_quaternion_xyzw'])
                assert good(error(body,b))
                poses[n]=body
            for f in (p,snap_path):files.append(dict(path=str(f),bytes=f.stat().st_size,sha256=sha256(f)))
            frames.append(dict(frame=p.stem,original_world_seconds=packet['native_world_time'],poses=poses,
                               source_packet=str(p),source_packet_sha256=sha256(p),source_snapshot_sha256=sha256(snap_path)))
        for f in (source/'session.json',source/'calibration.json'):files.append(dict(path=str(f),bytes=f.stat().st_size,sha256=sha256(f)))
        routes.append(dict(**g,source=str(source),frames=frames,count=len(frames),
                           spatial_timing='original paired camera callback body world poses'))
        print('extracted',g['route_id'],len(frames),flush=True)
    assert [r['count'] for r in routes]==[293,288,233,210]
    save(out/'source_manifest.json',dict(schema='trajectory-source-hashes-v1',files=files))
    save(out/'trajectory.json',dict(schema='camera-time-dual-spatial-trajectory-v1',map=MAP,routes=routes,
        total_pairs=sum(r['count'] for r in routes),source_manifest_sha256=sha256(out/'source_manifest.json'),
        excluded=[dict(session=routes[2]['session'],frame='000233',reason='No committed original packet')],
        dynamics_required=False,timing_replayed=False))

def native(c,req,out,pose_only=False):
    path=out.with_name(out.name+'_request.json');save(path,dict(map=MAP,output=str(out),pose_only=pose_only,vehicles=[dict(name=n,**req['poses'][n]) for n in NAMES]))
    c.call('simRunConsoleCommand','SurfaceLidar.CapturePaused '+str(path))
    result=wait_json(out/'result.json')
    if not result['complete']:raise RuntimeError('Native range rejected: '+str(result))
    if pose_only:
        if result['transport']!='paused_replay_pose_only':raise ValueError('Wrong placement transport')
        return
    data={}
    for n in NAMES:
        meta=json.loads((out/n/'acquisition.json').read_text());pts=np.fromfile(out/n/'points_sensor_ned.f32',dtype='<f4').reshape(-1,3)
        if meta['surface_backend']!='raster_first_surface_v1' or not meta['paused_trajectory_snapshot']:raise ValueError('Wrong range backend/transport')
        if pts.shape!=(131072,3) or not np.isfinite(pts).all():raise ValueError('Invalid native range payload')
        assert meta['channels']==128 and meta['columns_per_sweep']==1024
        assert len(meta['chunks'])==1 and meta['chunks'][0]['columns']==list(range(1024))
        if np.linalg.norm(pts,axis=1).max()>meta['range_m']+.001:raise ValueError('Out-of-range return')
        meta.update(observed_columns=1024,unobserved_columns=0)
        data[n]=(pts,meta)
    return data

def snapshot(c,template,out):
    out.mkdir(parents=True,exist_ok=False);p=out/'request.json';save(p,dict(template,output=str(out)))
    before=time.monotonic_ns();c.call('simRunConsoleCommand','LabelAudit.Capture '+str(p));after=time.monotonic_ns()
    result=wait_json(out/'snapshot.json',600)
    if not result.get('complete') or not result['world_paused'] or result['live_capture']:raise ValueError('Invalid paused label snapshot: '+str(result.get('error')))
    if result['world_time_before']!=result['world_time_after']:raise ValueError('World advanced in paused capture')
    result['host_rpc_monotonic_bounds_ns']=[before,after];result['arrival_wall_ns']=time.time_ns()
    return result

def measure_origins(c):
    result={}
    for n in NAMES:
        local=c.call('simGetVehiclePose',n);world=c.call('simGetObjectPose',n,False)
        result[n]=[(world['position'][k]-local['position'][k])*s for k,s in zip(('x_val','y_val','z_val'),(100,100,-100))]
    return result

def body_ue(meta,origin):
    p=np.asarray(meta['chunks'][0]['body_pose_local_ned_gt'])
    return dict(position_cm=(p[:3]*[100,100,-100]+origin).tolist(),quaternion_xyzw=(p[3:]*[-1,-1,1,1]).tolist())

def capture_frame(c,template,origins,session,row,index,run_id,repeat=False):
    host_start_ns=time.time_ns()
    if shutil.disk_usage(session).free<25*(1<<30):raise RuntimeError('Less than 25 GiB free; retain partial data')
    stem=f'{index:06d}'
    if (session/'commits'/f'{stem}.json').exists():raise ValueError('Capture refuses an existing committed frame')
    # Grass/texture streaming requires world ticks at the next view location.
    # This does not replay historical dynamics: the precise pose is reset again
    # after the warm-up, then both range and image use the same paused state.
    native(c,row,session/'streaming_warmup'/stem,pose_only=True)
    c.call('simPause',False);time.sleep(1.0);c.call('simPause',True);time.sleep(.1)
    data=native(c,row,session/'native'/stem)
    snap=snapshot(c,template,session/'render'/stem)
    packets={};audits={}
    for n,(pts,meta) in data.items():
        cam=camera_capture_metadata(snap,n);e=error(body_ue(meta,origins[n]),row['poses'][n]);e2=error(cam['ue_world_vehicle_pose_gt'],row['poses'][n])
        if not good(e) or not good(e2):raise ValueError(f'Trajectory mismatch {n}: {e} {e2}')
        if meta['chunks'][0]['world_start_seconds']!=snap['world_time_before']:raise ValueError('Range/image world time differs')
        valid=np.linalg.norm(pts,axis=1)>0
        packets[n]=dict(lidar=dict(point_cloud=pts.ravel().tolist(),groundtruth=['render_surface_semantic_unassigned' if x else 'out_of_range' for x in valid],time_stamp=int(meta['chunks'][0]['stamp_end_ns'])),
            lidar_acquisition=meta,camera_capture=cam,canonical_rgb=f'render/{stem}/{n}_rgb.png',capture_world_time=snap['world_time_before'],
            timing_status='paused native sensor export before same-paused-world image; original time axis is a separate mapping')
        audits[n]=dict(lidar_body_error=e,camera_body_error=e2,returns=int(valid.sum()),observed_columns=1024,
            scan_sequence=meta['scan_sequence'],world_seconds=snap['world_time_before'])
    if repeat:
        again=native(c,row,session/'repeat'/stem)
        for n,(pts,meta) in data.items():
            delta=float(np.abs(pts-again[n][0]).max());audits[n]['repeat_max_coordinate_delta_m']=delta
            if delta>.0001:raise ValueError('Paused geometry changed after label restore '+n+' '+str(delta))
    frame=dict(host_start_ns=host_start_ns,host_end_ns=time.time_ns(),capture_attempt_id=run_id,native_world_time=snap['world_time_before'],world_paused=True,
        render=f'render/{stem}',labels=f'labels/{stem}',render_arrival_wall_ns=snap['arrival_wall_ns'],
        render_request_rpc_monotonic_bounds_ns=snap['host_rpc_monotonic_bounds_ns'],replay_origin=dict(source_frame=row['frame'],
            source_packet=row['source_packet'],source_packet_sha256=row['source_packet_sha256'],original_world_seconds=row['original_world_seconds']),**packets)
    p=session/(stem+'.msgpack');tmp=p.with_suffix('.msgpack.part');tmp.write_bytes(msgpack.packb(frame,use_bin_type=True));tmp.replace(p)
    # Commit seals every raw member of this frame. An interrupted frame is never reusable.
    paths=[p]+list((session/'render'/stem).rglob('*'))
    for kind in ('native','repeat','streaming_warmup'):
        paths += list((session/kind/stem).rglob('*'))+[session/kind/(stem+'_request.json')]
    hashes=[dict(path=str(p.relative_to(session)),bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(paths) if p.is_file()]
    commit=dict(frame=stem,source_frame=row['frame'],original_world_seconds=row['original_world_seconds'],audits=audits,files=hashes)
    save(session/'commits'/f'{stem}.json',commit)
    return commit

def run_capture(out,trajectory,baseline,mode,resume=False):
    global ENGINE
    if out.exists() and not resume:raise ValueError('Use a fresh capture directory or explicit --resume')
    if resume:
        prior=json.loads((out/'run.json').read_text())
        if prior['mode']!=mode or prior['trajectory_sha256']!=sha256(trajectory) or prior['baseline_sha256']!=sha256(baseline):raise ValueError('Resume inputs/code admission changed')
        if (out/'capture_result.json').exists():raise ValueError('Completed capture cannot be resumed')
    for port in (41451,41452):
        with socket.socket() as s:
            if s.connect_ex(('127.0.0.1',port))==0:raise RuntimeError('Existing simulator preserved')
    out.mkdir(parents=True,exist_ok=resume);admission=verify_semantic_baseline(SETTINGS,baseline_path=baseline)
    attempt=out if not resume else out/'attempts'/str(time.time_ns());attempt.mkdir(parents=True,exist_ok=True)
    save(attempt/'admission.json',admission)
    traj=json.loads(trajectory.read_text());save(out/'trajectory.json',traj);save(out/'settings.json',json.loads(SETTINGS.read_text()))
    save(attempt/'run.json',dict(schema='paused-spatial-reacquisition-v1',mode=mode,command=sys.argv,trajectory_sha256=sha256(trajectory),baseline_sha256=sha256(baseline),started_ns=time.time_ns()))
    argv=[str(ROOT/'scripts/open_hercules_terrain.sh'),'--render-labels',MAP,'-game','-RenderOffscreen','-nosound','-unattended','-settings='+str(SETTINGS),'-abslog='+str(attempt/'engine_native.log')]
    save(attempt/'engine_command.json',argv);engine=subprocess.Popen(argv,stdout=(attempt/'engine.log').open('w'),stderr=subprocess.STDOUT)
    ENGINE=engine
    c=None;tracking=False;runid=uuid.uuid4().hex;sessions=[]
    try:
        end=time.monotonic()+240
        while time.monotonic()<end:
            if engine.poll() is not None:raise RuntimeError('Engine startup failed')
            try:c=RPC('127.0.0.1',41451,timeout=240);c.call('listVehicles');break
            except OSError:time.sleep(.5)
        if c is None:raise TimeoutError('Engine startup')
        loaded=json.loads(c.call('getSettingsString'));assert loaded==json.loads(SETTINGS.read_text());save(out/'loaded_settings.json',loaded)
        rocks('127.0.0.1',attempt/'streamed',runid,MAP,'start',small_rock_collision_policy='sensor_only');tracking=True
        command(c,attempt/'scene','vehicle_repair',runid,'repair_vehicle')
        template=context('127.0.0.1',ROOT/'configs/render_label_rules.json',MAP)
        # Convert vehicle surfaces before any semantic material swap touches the
        # animated render proxy. Replay intentionally has no bone/physics journal.
        c.call('simPause',True);time.sleep(.3);origins=measure_origins(c)
        native(c,traj['routes'][0]['frames'][0],attempt/'prelabel_reference_mesh')
        c.call('simPause',False);template['require_vehicle_sources']=False
        prepare('127.0.0.1',template)
        # Ordinary live capture is checked before selecting the paused path.
        from teleop.live_labels import request_snapshot
        request_snapshot('127.0.0.1',template,attempt/'normal_live_snapshot',timeout=600)
        for n in NAMES:
            live=c.call('getLidarData','LidarSensor1',n);m=json.loads(live['recording_metadata']);assert m['surface_backend']=='raster_first_surface_v1' and not m['paused_trajectory_snapshot']
        save(attempt/'normal_live_check.json',dict(passed=True,live_capture_and_rpc_schema_checked=True,vehicle_surface='replay reference mesh; ordinary vehicle physics not certified by this check'))
        c.call('simPause',True);time.sleep(.5)
        template.update(allow_live_capture=False,resolve_paused_vehicle_pose=True,profile='paused spatial trajectory native render; dynamics/timing not replayed')
        for r in traj['routes']:
            session=out/'recordings'/r['session'];session.mkdir(parents=True,exist_ok=resume)
            # Let the original level update streaming around the route's start.
            warm=session if not resume else attempt/'warmup'/r['session'];warm.mkdir(parents=True,exist_ok=True)
            native(c,r['frames'][0],warm/'warmup_pose');c.call('simPause',False);time.sleep(3);c.call('simPause',True);time.sleep(.3)
            # Clear old active captures before labels can temporarily swap materials.
            native(c,r['frames'][0],warm/'warmup_range')
            if (session/'calibration.json').exists():
                previous=json.loads((session/'calibration.json').read_text())['local_ned_origins_ue_cm']
                if any(np.linalg.norm(np.asarray(previous[n])-origins[n])>.001 for n in NAMES):raise ValueError('Resume local/world origins changed')
            else:save(session/'calibration.json',dict(map=MAP,local_ned_origins_ue_cm=origins,passed=True,method='stationary absolute/local origin measurement before actor replay'))
            indices=sorted(set((0,r['count']//2,r['count']-1))) if mode=='e2e' else list(range(r['count']))
            meta=dict(schema='hercules-trajectory-resampling-v1',source_session=r['session'],route_id=r['route_id'],split=r['split'],spatial_group=r['spatial_group'],map=MAP,
                settings=loaded,frames=0,error=None,synchronization='dual vehicles fixed in paused world; native range then atomic RGB/semantic/depth',
                dynamics_replayed=False,timing_replayed=False,canonical_rgb='render/<frame>/<vehicle>_rgb.png',geometry_source='native_raster_surface_lidar',
                source_frames=[r['frames'][i]['frame'] for i in indices],run_id=runid,baseline_sha256=sha256(baseline))
            save(session/'session.json',meta)
            for j,i in enumerate(indices):
                committed=session/'commits'/f'{j:06d}.json'
                if committed.exists():
                    prior=json.loads(committed.read_text())
                    if prior['source_frame']!=r['frames'][i]['frame']:raise ValueError('Resume trajectory mapping changed')
                    for f in prior['files']:
                        if sha256(session/f['path'])!=f['sha256']:raise ValueError('Committed frame changed')
                    meta['frames']=j+1;save(session/'session.json',meta);continue
                # Preserve partial members before trying the same frame again.
                members=[session/(f'{j:06d}.msgpack'+suffix) for suffix in ('','.part')]
                members += [session/k/f'{j:06d}' for k in ('native','render','repeat','streaming_warmup')]
                members += [session/k/(f'{j:06d}'+'_request.json') for k in ('native','repeat','streaming_warmup')]
                for old in members:
                    if old.exists():
                        retained=session/'interrupted'/str(time.time_ns())/old.relative_to(session);retained.parent.mkdir(parents=True,exist_ok=True);old.rename(retained)
                commit=capture_frame(c,template,origins,session,r['frames'][i],j,runid,repeat=(i in (0,r['count']//2,r['count']-1)))
                meta['frames']=j+1;save(session/'session.json',meta)
                if j%10==0 or j+1==len(indices):print(json.dumps(dict(route=r['route_id'],completed=j+1,total=len(indices),source_frame=r['frames'][i]['frame'],returns={n:commit['audits'][n]['returns'] for n in NAMES})),flush=True)
            save(session/'capture_complete.json',dict(frames=len(indices),error=None,original_frames=meta['source_frames'],status='raw_complete_labels_pending'))
            sessions.append(str(session));save(out/'capture_progress.json',dict(sessions=sessions,status='capturing'))
        save(out/'capture_result.json',dict(status='raw_complete',sessions=sessions,mode=mode))
    finally:
        if tracking:
            try:rocks('127.0.0.1',attempt/'streamed',runid,MAP,'stop');rock_seal(attempt/'streamed',runid)
            except Exception as e:save(attempt/'cleanup_error.json',dict(error=repr(e)))
        if c:c.close()
        if engine.poll() is None:stop_engine(engine.pid);engine.wait(timeout=20)
        ENGINE=None

def finalize(out):
    capture=json.loads((out/'capture_result.json').read_text());assert capture['status']=='raw_complete'
    rows=[]
    for s in capture['sessions']:
        session=Path(s);meta=json.loads((session/'session.json').read_text());commits=sorted((session/'commits').glob('*.json'));reports=[]
        assert len(commits)==meta['frames']
        for p in commits:
            commit=json.loads(p.read_text())
            for f in commit['files']:
                if sha256(session/f['path'])!=f['sha256']:raise ValueError('Raw frame changed: '+f['path'])
            stem=commit['frame'];labels=session/'labels'/stem
            if not labels.exists():decode_folder(session/'render'/stem,labels)
            report=json.loads((labels/'report.json').read_text());reports.append(dict(frame=stem,source_frame=commit['source_frame'],accepted=report['accepted'],metrics=report['frames'],audits=commit['audits']))
            if int(stem)%20==0:print('decoded',session.name,stem,flush=True)
        accepted=sum(r['accepted'] for r in reports);meta.update(labels_status='decoded_offline',labels_accepted=accepted,labels_generated=len(reports))
        save(session/'session.json',meta);save(session/'acceptance.json',dict(passed=accepted==len(reports),frames=reports))
        mapping=[]
        for p in sorted(session.glob('[0-9]'*6+'.msgpack')):
            frame=msgpack.unpackb(p.read_bytes(),raw=False)
            mapping.append(dict(derived_frame=p.stem,**frame['replay_origin']))
        save(session/'source_mapping.json',mapping)
        members=[dict(path=str(p.relative_to(session)),sha256=sha256(p),bytes=p.stat().st_size) for p in sorted(session.rglob('*')) if p.is_file() and p.name!='manifest.json']
        save(session/'manifest.json',dict(schema='derived-recording-seal-v1',files=members,source_session=meta['source_session']))
        rows.append(dict(session=session.name,source_session=meta['source_session'],frames=len(reports),accepted=accepted,split=meta['split'],path=str(session),manifest_sha256=sha256(session/'manifest.json')))
    passed=all(r['frames']==r['accepted'] for r in rows)
    save(out/'acceptance.json',dict(passed=passed,sessions=rows,total_pairs=sum(r['frames'] for r in rows),total_accepted=sum(r['accepted'] for r in rows),
        semantics_scope='task camera image labels; full-circle range returns remain semantic-unassigned',timing_replayed=False,dynamics_replayed=False))
    if not passed:raise ValueError('Original semantic quality gate rejected frames; inspect preserved reports')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['extract','capture','finalize']);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--trajectory',type=Path);p.add_argument('--baseline',type=Path);p.add_argument('--resume',action='store_true');p.add_argument('--mode',choices=['e2e','all'],default='e2e');a=p.parse_args();out=a.output.resolve()
    if a.action=='extract':extract(out)
    elif a.action=='finalize':finalize(out)
    else:
        if not a.trajectory or not a.baseline:p.error('capture requires --trajectory and --baseline')
        try:run_capture(out,a.trajectory.resolve(),a.baseline.resolve(),a.mode,a.resume)
        except Exception as e:
            if out.exists():save(out/'failure.json',dict(error=repr(e),command=sys.argv,wall_ns=time.time_ns()))
            raise
if __name__=='__main__':main()
