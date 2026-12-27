"""Continuous atomic RGB/label capture and bounded background decoding.

No simPause calls. RGB+semantic+depth are captured in one engine callback;
auxiliary LiDAR/state RPC samples retain their own timestamps.
"""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout, redirect_stderr
import multiprocessing
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid
from .rpc import RPC

ROOT=Path(__file__).resolve().parents[2]


def context(host, rules_path, map_name):
    # Fail before driving/recording if the selected Python cannot decode labels.
    import numpy
    from PIL import Image
    import msgpack
    if msgpack.Packer.__module__ != 'msgpack._cmsgpack':
        raise RuntimeError('Continuous capture requires binary msgpack for responsive controls. '
                           'Use start_manual_recording_ready.sh or install msgpack in the selected interpreter.')
    rules=json.loads(Path(rules_path).read_text())
    module=ROOT/'scripts/unreal/RuntimeLabelExport'
    binary=ROOT/'artifacts/scene_labels/inspection/Binaries/Linux/libUnrealEditor-RuntimeLabelExport.so'
    if not binary.exists() or binary.stat().st_mtime<max(p.stat().st_mtime for p in module.iterdir() if p.is_file()):
        raise RuntimeError('Build InspectionEditor first; native module is missing or stale')
    airsim=ROOT/'artifacts/scene_labels/inspection/Plugins/AirSim'
    airsim_binary=airsim/'Binaries/Linux/libUnrealEditor-AirSim.so'
    airsim_sources=(p for pattern in ('UnrealLidarSensor.*','SurfaceLidar.*')
                    for p in (airsim/'Source/UnrealSensors').glob(pattern))
    if not airsim_binary.exists() or airsim_binary.stat().st_mtime<max(p.stat().st_mtime for p in airsim_sources if p.is_file()):
        raise RuntimeError('Build InspectionEditor first; AirSim LiDAR module is missing or stale')
    c=RPC(host,41451,timeout=10)
    try:
        if c.call('simIsPaused'):raise RuntimeError('Unpause simulation before continuous recording')
        settings=json.loads(c.call('getSettingsString'))
    finally:c.close()
    if rules['map']!=map_name:raise ValueError('Map does not match label rules')
    cameras=[]
    for name,key in [('Husky1','front_center'),('Drone1','bottom_center')]:
        camera=settings['Vehicles'][name]['Cameras'][key]
        image=next(v for v in camera['CaptureSettings'] if v['ImageType']==0)
        if camera.get('Gimbal',{}).get('Stabilization',0):raise ValueError('Stabilized camera mount requires native camera tracking')
        cameras.append(dict(name=name,camera_name=key,width=image['Width'],height=image['Height'],fov=image['FOV_Degrees'],
            mount_position_cm=[100*camera.get('X',0),100*camera.get('Y',0),-100*camera.get('Z',0)],
            mount_pitch_yaw_roll=[camera.get('Pitch',0),camera.get('Yaw',0),camera.get('Roll',0)]))
    return dict(rules=rules,cameras=cameras,map=map_name,
        module_binary_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in module.iterdir() if p.is_file()},
        profile='continuous atomic game-thread RGB/depth/material capture; no simPause; original opacity/WPO/PDO; asynchronous decoding',
        allow_live_capture=True,require_vehicle_sources=True)


def request_snapshot(host, template, output, *, prepare=False, timeout=90):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=False)
    request=dict(template,output=str(output),prepare_only=prepare)
    path=output/'request.json';path.write_text(json.dumps(request,indent=2))
    client=RPC(host,41451,timeout=10)
    rpc_before=time.monotonic_ns()
    try:client.call('simRunConsoleCommand','LabelAudit.Capture '+str(path))
    finally:client.close()
    rpc_after=time.monotonic_ns()
    deadline=time.monotonic()+timeout;manifest=output/'snapshot.json'
    while not manifest.exists():
        if time.monotonic()>deadline:
            raise TimeoutError('Native capture timed out; start open_hercules_terrain.sh --render-labels and inspect engine log')
        time.sleep(.025)
    result=json.loads(manifest.read_text())
    if not result.get('complete'):raise RuntimeError('Native labels failed: '+str(result.get('error')))
    if not prepare:
        if not result.get('live_capture') or result.get('world_paused'):
            raise ValueError('Continuous recording unexpectedly paused')
        if result['world_time_before']!=result['world_time_after']:
            raise ValueError('RGB and label world state changed')
        if template.get('require_vehicle_sources'):
            state=result.get('vehicle_sources',{})
            if state.get('schema')!='native-vehicle-sources-v1' or not state.get('complete'):
                raise ValueError('Native vehicle bone/body/wheel sources are missing or incomplete')
            if state['world_seconds']!=result['world_time_before']:
                raise ValueError('Native vehicle sources differ from the image callback world state')
            from uav_ugv_fusion.scene_source_audit import validate_scene_sources
            validate_scene_sources(state.get('scene_sources',{}),result['world_time_before'])
    result['host_rpc_monotonic_bounds_ns']=[rpc_before,rpc_after]
    result['arrival_wall_ns']=time.time_ns()
    return result


def prepare(host, template):
    folder=ROOT/'artifacts/render_cache'/uuid.uuid4().hex
    print('Preparing label materials before recording; first shader build may take minutes...',flush=True)
    result=request_snapshot(host,template,folder,prepare=True,timeout=1800)
    # Let scene streaming/grass populate after the first world tick, then execute
    # a complete warm-up pass BEFORE controls/recording start. This catches lazy
    # material permutations that a prepare-only scan cannot see at map startup.
    time.sleep(2.)
    warmup=request_snapshot(host,template,folder/'warmup',timeout=1800)
    print(f"Label materials ready: {len(warmup['sources'])} sources; prepare {result['wall_seconds']:.1f}s, warmup {warmup['capture_wall_seconds']:.1f}s",flush=True)
    return folder


def decode_job(snapshot,output, *, retain_raw=False):
    log=output.parent/(output.name+'.decode.log');log.parent.mkdir(parents=True,exist_ok=True)
    from label_render_snapshot import decode_folder
    with log.open('w') as stream, redirect_stdout(stream), redirect_stderr(stream):
        returncode=decode_folder(snapshot,output)
    report=output/'report.json'
    if returncode not in (0,2) or not report.exists():
        raise RuntimeError(f'Label decoder failed; see {log}')
    result=json.loads(report.read_text())
    purged=0
    if result['accepted'] and not retain_raw:
        # Native float buffers are temporary decoder inputs. Their hashes and
        # quality results are retained in report.json; rejected frames retain
        # them for diagnosis. Keep the one canonical RGB and snapshot manifest.
        for path in snapshot.iterdir():
            if path.suffix in ('.rgba32f','.r32f') or path.name=='request.json':
                path.unlink()
                purged+=1
    return dict(accepted=result['accepted'],report=str(report),returncode=returncode,
                removed_decoder_intermediates=purged)


class LiveLabels:
    def __init__(self,host,template,session, *, deferred=False):
        self.host,self.template,self.session=host,template,Path(session)
        self.deferred=deferred
        # Two CPU workers match the two-frame admission bound. Compression can
        # overlap while native capture remains strictly single-flight.
        self.pool=(None if deferred else ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')))
        self.jobs=[];self.metadata=[];self.completed=[];self.closed=False;self.summary=None

    def _reap(self, raise_errors=False):
        pending=[];error=None
        if not hasattr(self,'completed'):self.completed=[]
        for name,future in self.jobs:
            if not future.done():pending.append((name,future));continue
            try:self.completed.append(dict(frame=name,**future.result()))
            except Exception as exc:
                self.completed.append(dict(frame=name,accepted=False,error=str(exc)))
                error=exc
        self.jobs=pending
        if raise_errors and error:raise error

    def ready(self):
        if self.deferred:return True
        # Retire completed futures: capture work stays O(1) over long sessions.
        self._reap(raise_errors=True)
        return len(self.jobs)<2

    def capture(self,index):
        name=f'{index:06d}';render=self.session/'render'/name
        manifest=request_snapshot(self.host,self.template,render)
        self.metadata.append(dict(frame=name,world_time=manifest['world_time_before'],
            snapshot_wall_seconds=manifest.get('snapshot_wall_seconds'),
            capture_wall_seconds=manifest['capture_wall_seconds'],world_paused=manifest['world_paused']))
        if not self.deferred:
            self.jobs.append((name,self.pool.submit(decode_job,render,self.session/'labels'/name)))
        return manifest

    def finish(self):
        if self.closed:return self.summary
        self.closed=True
        if self.pool:self.pool.shutdown(wait=True)
        self._reap()
        rows=sorted(self.completed,key=lambda row:row['frame'])
        report=dict(schema='hercules-continuous-labels-v1',frames=rows,captures=self.metadata,
            generated=len(rows),accepted=sum(r['accepted'] for r in rows),
            errors=sum('error' in r for r in rows),quality_gate=self.template['rules']['quality_gate'],
            status='pending_offline' if self.deferred else 'decoded',
            pending=len(self.metadata) if self.deferred else 0,
            synchronization='RGB/semantic/depth same engine callback; auxiliary sensors sampled before capture, not simultaneous')
        self.summary=report
        (self.session/('labels_pending.json' if self.deferred else 'labels_summary.json')).write_text(json.dumps(report,indent=2))
        return report
