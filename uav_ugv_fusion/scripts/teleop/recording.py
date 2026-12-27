"""Live, unsynchronised sensor recording with atomic frame commits."""
import json
import hashlib
import gzip
import math
import shutil
from pathlib import Path
import time
import uuid
import msgpack
from uav_ugv_fusion.run_binding import sha256, verify_intent, finish_manifest
from .rpc import RPC
from .imu_recording import IMUStream

# This is the fusion/recording camera allowlist. Pilot-only cameras must never be
# added here: downstream datasets assume exactly one task camera per vehicle.
FUSION_CAMERAS = {'Drone1': 'bottom_center', 'Husky1': 'front_center'}
AGENTS = [('Drone1', FUSION_CAMERAS['Drone1'], 41451, 'getMultirotorState'),
          ('Husky1', FUSION_CAMERAS['Husky1'], 41452, 'getCarState')]


def freeze_natural_scene_source(session_path, source, run_id):
    """Copy native geometry per session; the full asset capsule stays run-level."""
    source=Path(source).resolve();manifest=json.loads((source/'manifest.json').read_text())
    if manifest.get('schema')!='natural-scene-source-manifest-v1' or manifest.get('run_id')!=run_id:
        raise ValueError('Native scene source does not belong to this run')
    actual={str(p.relative_to(source)) for p in source.rglob('*') if p.is_file() and p.name!='manifest.json'}
    if actual!={row['path'] for row in manifest['files']}:raise ValueError('Native scene source inventory differs')
    for row in manifest['files']:
        path=(source/row['path']).resolve()
        if not path.is_relative_to(source) or sha256(path)!=row['sha256'] or path.stat().st_size!=row['bytes']:
            raise ValueError('Native scene source changed')
    target=Path(session_path)/'reference/natural_scene';shutil.copytree(source,target)
    for row in manifest['files']:
        if sha256(target/row['path'])!=row['sha256']:raise ValueError('Native source copy differs')
    return dict(path='reference/natural_scene/reference.json',sha256=sha256(target/'reference.json'),
        manifest_path='reference/natural_scene/manifest.json',manifest_sha256=sha256(target/'manifest.json'),
        scope='Native static heightfield/complex mesh source and rigid-rock repair probes; not certified risk labels')


def freeze_static_scene_source(session_path, reference_path, expected_map):
    """Preserve the exact independent static source bytes used by this session.

    This is a source artifact for later P2 reference construction, not certified
    runtime geometry, visibility, vehicle hazard, or training GT.
    """
    raw=Path(reference_path).read_bytes()
    reference=json.loads(raw)
    if reference.get('map')!=expected_map:
        raise ValueError('Static scene source map mismatch')
    archive=Path(reference_path).with_name('surfaces.json.gz')
    archive_raw=archive.read_bytes()
    scene_payload=gzip.decompress(archive_raw)
    if hashlib.sha256(scene_payload).hexdigest()!=reference.get('sha256'):
        raise ValueError('Static scene archive does not match summary SHA-256')
    scene=json.loads(scene_payload)
    if scene.get('map')!=expected_map:
        raise ValueError('Static scene archive map mismatch')
    folder=Path(session_path)/'reference'
    folder.mkdir(exist_ok=False)
    target=folder/'surface_export.json'
    target.write_bytes(raw)
    (folder/'surfaces.json.gz').write_bytes(archive_raw)
    return dict(path='reference/surface_export.json',
        sha256=hashlib.sha256(raw).hexdigest(),source_path=str(Path(reference_path).resolve()),
        source_scene_id=reference.get('sha256'),
        geometry_path='reference/surfaces.json.gz',
        geometry_sha256=hashlib.sha256(archive_raw).hexdigest(),
        status='frozen static source only; runtime geometry/visibility/hazard GT unverified')


def freeze_runtime_collision_source(client, session_path, expected_map, run_id=None):
    """Ask the running game for its exact component/instance state before capture.

    This export is evidence, not a certified collision oracle: complex triangle
    shapes, terrain support and controlled vehicle passages remain separate.
    """
    target=Path(session_path)/'reference'/'runtime_instances.json'
    command='LabelAudit.DumpRuntimeCollision '+str(target.resolve())
    if run_id:command+=' '+run_id
    client.call('simRunConsoleCommand',command)
    deadline=time.monotonic()+30
    while not target.exists() and time.monotonic()<deadline:
        time.sleep(.05)
    if not target.exists():
        raise RuntimeError('Runtime collision exporter did not produce a file')
    raw=target.read_bytes()
    data=json.loads(raw)
    if (data.get('schema') not in ('hercules-runtime-render-collision-v1','hercules-runtime-render-collision-v2') or
            data.get('world_package')!=expected_map or
            not data.get('render_instances') or not data.get('collision_instances')):
        raise ValueError('Runtime collision export scope or content mismatch')
    if run_id and data.get('run_id')!=run_id:
        raise ValueError('Runtime export is not bound to the preallocated run ID')
    return dict(path='reference/runtime_instances.json',sha256=hashlib.sha256(raw).hexdigest(),
                world_package=data['world_package'],world_time_seconds=data['world_time_seconds'],
                render_instances=len(data['render_instances']),
                collision_instances=len(data['collision_instances']),
                status='runtime component snapshot; collision completeness and vehicle query unverified')


def parse_lidar_acquisition(lidar):
    """Require native scan metadata; a later state RPC is not a scan pose."""
    raw = lidar.pop('recording_metadata', None)
    if not raw:
        raise ValueError('Native LiDAR acquisition metadata missing; rebuild AirSim plugin')
    metadata = json.loads(raw)
    if metadata.get('schema') != 'hercules-lidar-acquisition-v1':
        raise ValueError('Unsupported LiDAR acquisition metadata schema')
    channels, columns = metadata.get('channels'), metadata.get('columns_per_sweep')
    if not isinstance(channels, int) or not isinstance(columns, int) or channels <= 0 or columns <= 0:
        raise ValueError('Invalid LiDAR scan dimensions')
    cloud = lidar.get('point_cloud', [])
    if len(cloud) != channels * columns * 3:
        raise ValueError('LiDAR scan size does not match acquisition metadata')
    chunks = metadata.get('chunks')
    if not isinstance(chunks, list) or not chunks:
        raise ValueError('LiDAR scan has no acquisition chunks')
    seen = set()
    for chunk in chunks:
        start, end = int(chunk['stamp_start_ns']), int(chunk['stamp_end_ns'])
        pose = chunk['body_pose_local_ned_gt']
        mount = chunk['sensor_mount_pose']
        indices = chunk['columns']
        if end < start or len(pose) != 7 or len(mount) != 7 or not indices:
            raise ValueError('Invalid LiDAR acquisition chunk')
        if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in pose + mount):
            raise ValueError('Nonfinite LiDAR acquisition pose')
        for index in indices:
            if not isinstance(index, int) or not 0 <= index < columns or index in seen:
                raise ValueError('Invalid or duplicate LiDAR column index')
            seen.add(index)
    metadata['observed_columns'] = len(seen)
    metadata['unobserved_columns'] = columns-len(seen)
    return metadata


def capture_auxiliary(client, name, camera, state_method):
    """Bracket sensor RPC reads for future clock audits; never claim deskew.

    Host monotonic bounds measure RPC intervals, not sensor acquisition time.
    Scan-time body poses/per-point timestamps still need the sensor backend.
    """
    bounds = {}
    arrivals = {}
    def read(key, method, *args):
        before = time.monotonic_ns()
        value = client.call(method, *args)
        bounds[key] = [before, time.monotonic_ns()]
        arrivals[key] = time.time_ns()
        return value
    state_before = read('state_before', state_method, name)
    lidar = read('lidar', 'getLidarData', 'LidarSensor1', name)
    acquisition = parse_lidar_acquisition(lidar)
    state = read('state_after', state_method, name)
    pose = read('vehicle_pose', 'simGetVehiclePose', name)
    collision = read('collision', 'simGetCollisionInfo', name)
    return dict(lidar=lidar, lidar_acquisition=acquisition, state=state, state_before_lidar_rpc=state_before,
        vehicle_pose=pose, collision=collision,
        rpc_monotonic_bounds_ns=bounds, rpc_arrival_wall_ns=arrivals,
        timing_status='native LiDAR chunk pose/time; no calibrated UE/AirSim clock mapping or per-ray times')


def camera_capture_metadata(manifest, name):
    camera = next((c for c in manifest['request']['cameras'] if c['name'] == name), None)
    if camera is None:
        raise ValueError('Native snapshot missing camera '+name)
    width, height, fov = camera['width'], camera['height'], camera['fov']
    if width <= 0 or height <= 0 or not 0 < fov < 180:
        raise ValueError('Invalid native camera intrinsics')
    focal = width/(2*math.tan(math.radians(fov)/2))
    return dict(camera_name=camera['camera_name'], width=width, height=height,
        horizontal_fov_degrees=fov, intrinsics_px=[[focal,0,(width-1)/2],[0,focal,(height-1)/2],[0,0,1]],
        pixel_coordinates='zero-based pixel centres; pinhole principal point (size-1)/2',
        distortion='none_in_simulation', camera_axes='Unreal camera: +X forward, +Y right, +Z up',
        ue_world_pose_gt=dict(position_cm=camera['position_cm'], quaternion_xyzw=camera['quaternion_xyzw']),
        ue_world_vehicle_pose_gt=dict(position_cm=camera['vehicle_position_cm'],
                                      quaternion_xyzw=camera['vehicle_quaternion_xyzw']),
        configured_body_mount_ue=dict(position_cm=camera['mount_position_cm'],
                                      pitch_yaw_roll_degrees=camera['mount_pitch_yaw_roll']),
        pose_source=camera['pose_source'], pose_version=manifest.get('schema'),
        pose_airlib_ns=camera.get('pose_airlib_ns'),
        pose_engine_monotonic_seconds=camera.get('pose_engine_monotonic_seconds'),
        pose_world_seconds=camera.get('pose_world_seconds'))


def measure_origins(clients, reference):
    """Bracket absolute pose by local poses; refuse motion-contaminated origins.

    This fork's simGetObjectPose(name, False) is absolute world NED metres.
    Keep both platforms stopped while opening the panel for this measurement.
    """
    result = {'map': reference['map'], 'source_scene_id': reference['sha256'],
              'passed': False, 'method': 'stationary bracket of absolute/local poses',
              'measured_ns': time.time_ns(), 'local_ned_origins_ue_cm': {},
              'local_pose_bracket_motion_m': {}}
    for client, (name, _, _, _) in zip(clients, AGENTS):
        before = client.call('simGetVehiclePose', name)['position']
        absolute = client.call('simGetObjectPose', name, False)['position']
        after = client.call('simGetVehiclePose', name)['position']
        keys = ['x_val', 'y_val', 'z_val']
        values = [p[k] for p in (before, absolute, after) for k in keys]
        if not all(math.isfinite(x) for x in values):
            raise ValueError('Invalid world/local pose: ' + name)
        motion = math.sqrt(sum((after[k]-before[k])**2 for k in keys))
        if motion > .02:
            raise ValueError('Keep both vehicles stopped while opening the panel; origin bracket moved >2 cm')
        result['local_pose_bracket_motion_m'][name] = motion
        result['local_ned_origins_ue_cm'][name] = [
            100*sign*(absolute[k]-(before[k]+after[k])/2) for k,sign in zip(keys,(1,1,-1))]
    result['passed'] = True
    return result


def capture(client, name, camera, state_method):
    start = time.time_ns()
    images = client.call('simGetImages', [dict(camera_name=camera, image_type=t,
                         pixels_as_float=t == 1, compress=t != 1) for t in (0, 1, 5)], name)
    if len(images) != 3:
        raise ValueError(f'{name}: expected RGB, depth, segmentation')
    for image in images:
        size = image['width'] * image['height']
        if size <= 0:
            raise ValueError(f'{name}: empty image')
        if image['pixels_as_float']:
            values = image['image_data_float']
            if len(values) != size or not any(math.isfinite(x) and x > 0 for x in values):
                raise ValueError(f'{name}: invalid depth')
        elif not image['image_data_uint8']:
            raise ValueError(f'{name}: empty PNG')
    lidar = client.call('getLidarData', 'LidarSensor1', name)
    if not lidar['point_cloud'] or len(lidar['point_cloud']) % 3:
        raise ValueError(f'{name}: invalid LiDAR')
    return dict(images=images, lidar=lidar,
                state=client.call(state_method, name),
                camera_info=client.call('simGetCameraInfo', camera, name),
                vehicle_pose=client.call('simGetVehiclePose', name),
                collision=client.call('simGetCollisionInfo', name),
                host_start_ns=start, host_end_ns=time.time_ns())


class Recorder:
    def __init__(self, root, settings, map_name, calibration=None, live_settings=None, episode_metadata=None,
                 run_intent_path=None):
        intent=verify_intent(run_intent_path) if run_intent_path else None
        requested_settings=json.loads(Path(settings).read_text())
        if live_settings is not None and live_settings!=requested_settings:
            raise ValueError('Live engine settings differ from requested recording settings')
        if intent and intent['episode']!=episode_metadata:
            raise ValueError('Run intent episode differs from recorded episode')
        self.path = Path(root) / (time.strftime('%Y%m%d-%H%M%S') + '-' + uuid.uuid4().hex[:8])
        self.path.mkdir(parents=True, exist_ok=False)
        self.count = 0
        self.meta = dict(schema='hercules-keyboard-v1', map_user_label=map_name,
                         recording_contract_version='hercules-recording-contract-v2',
                         settings=live_settings if live_settings is not None else requested_settings,
                         synchronization='sequential live RPC; NOT synchronized ground truth',
                         coordinates='LiDAR/body AirSim local NED metres; render camera/body UE world centimetres, X/Y horizontal Z up',
                         started_ns=time.time_ns(), episode=episode_metadata,
                         split_group_status='provided' if episode_metadata else 'missing; exclude from official split')
        if intent:
            self.meta.update(run_id=intent['run_id'],episode_id=intent['episode_id'],
                run_intent_path=str(Path(run_intent_path).resolve()),
                run_intent_sha256=sha256(run_intent_path),
                scene_source_capsule=intent.get('scene_source_capsule'))
            self.meta['streamed_rock_journal_path']=intent.get('streamed_rock_journal_path')
            self.meta['rigid_vegetation_reference_path']=intent.get('rigid_vegetation_reference_path')
            self.meta['vehicle_source_contract']=intent.get('vehicle_source_contract')
            self.meta['scene_source_contract']=intent.get('scene_source_contract')
            self.meta['small_rock_collision_policy']=intent.get('small_rock_collision_policy','rigid')
        self.meta['timing_contract'] = dict(version='rpc-brackets-v1',
            native_render_clock='UE world seconds', sensor_clock='AirSim nanoseconds',
            host_clock='monotonic_ns for RPC brackets; time_ns for session wall time',
            clock_mapping=None, scan_pose='native LiDAR pose for each acquisition chunk', pose_covariance=None,
            point_time='native time interval per LiDAR chunk; no per-ray timestamps',
            calibrated_extrinsics_version=None)
        self.meta['provenance'] = dict(geometry_source='native_lidar_sensor_local',
            semantic_source='native_same_state_render_supervision',
            pose_source='simulation_ground_truth_only', uncertainty_source=None,
            clock_calibration_id=None, encoder_id=None)
        (self.path / 'session.json').write_text(json.dumps(self.meta, indent=2))
        if calibration:
            (self.path / 'calibration.json').write_text(json.dumps(calibration, indent=2))

    def write_frame(self, frame):
        number = f'{self.count:06d}'
        temporary = self.path / (number + '.msgpack.part')
        temporary.write_bytes(msgpack.packb(frame, use_bin_type=True))
        temporary.rename(self.path / (number + '.msgpack'))
        self.count += 1

    def finish(self, error=None):
        self.meta.update(ended_ns=time.time_ns(), frames=self.count, error=error)
        (self.path / 'session.json').write_text(json.dumps(self.meta, indent=2))


def record_loop(app):
    clients = []
    recorder = None
    labeler = None
    imu_streams = []
    def finish(error=None):
        nonlocal recorder, labeler, imu_streams
        if recorder is None:
            return
        recorder.meta['capture_stopped_ns'] = time.time_ns()
        if hasattr(app,'control_latency_report'):
            recorder.meta['control_rpc_latency']=app.control_latency_report()
        if imu_streams:
            for stream in imu_streams:stream.stop_event.set()
            summaries = [stream.finish() for stream in imu_streams]
            recorder.meta['imu_streams'] = summaries
            if any(row['status'] != 'complete' for row in summaries):
                error = error or 'Native IMU stream failed; inspect session.json'
            imu_streams=[]
        if labeler:
            app.report('record', ('Saving raw buffers for offline labels: ' if labeler.deferred else
                                 'Finalizing background labels: ')+str(recorder.path))
            try:
                summary=labeler.finish()
                recorder.meta['labels_status']=summary['status']
                recorder.meta['labels_summary']='labels_pending.json' if labeler.deferred else 'labels_summary.json'
                recorder.meta['labels_accepted']=summary['accepted']
                recorder.meta['labels_generated']=summary['generated']
                if summary['errors']:
                    error=error or 'Label decoding failed; inspect labels_summary.json'
            except Exception as exc:
                error=error or 'Label finalization failed: '+str(exc)
            finally:
                labeler=None
        if hasattr(app,'freeze_control_events'):
            recorder.meta['control_events']=app.freeze_control_events(recorder.path)
        recorder.finish(error)
        intent=getattr(app.args,'run_intent',None)
        if recorder.meta.get('labels_status')=='pending_offline':
            # Final byte sealing follows offline generation, after engine exit.
            (recorder.path/'capture_complete.json').write_text(json.dumps(dict(
                frames=recorder.count, ended_ns=recorder.meta['ended_ns'], error=error,
                status='raw_saved_labels_pending', final_manifest_pending=True),indent=2))
        elif intent:finish_manifest(recorder.path,intent)
        app.report('record', f'Saved {recorder.count} frames: {recorder.path}')
        recorder=None
    try:
        for _, _, port, _ in AGENTS:
            clients.append(RPC(app.args.host, port, timeout=10))
        calibration, reference = None, None
        try:
            reference = json.loads(Path(app.args.reference).read_text())
            if reference['map'] != app.args.map:
                raise ValueError('Map label does not match the exported surface reference')
            calibration = measure_origins(clients, reference)
            app.report('calibration', 'Measured origins for ' + reference['map'])
        except Exception as exc:
            app.report('calibration', 'Unavailable for labels: ' + str(exc))
        next_calibration_try = time.monotonic()+2
        while not app.quit.is_set():
            if not app.record.is_set():
                if calibration is None and reference and reference['map']==app.args.map and time.monotonic()>=next_calibration_try:
                    with app.lock:
                        stopped = app.stopped
                    if stopped:
                        try:
                            calibration = measure_origins(clients, reference)
                            app.report('calibration', 'Measured stationary origins for ' + reference['map'])
                        except Exception as exc:
                            app.report('calibration', 'Waiting for stationary vehicles: ' + str(exc))
                    next_calibration_try = time.monotonic()+2
                if recorder:
                    finish()
                app.quit.wait(.1)
                continue
            if recorder is None:
                app.report('record', 'Preparing scene sources in recorder process; controls remain active')
                if getattr(app.args,'labels','off') == 'render' and calibration is None:
                    raise ValueError('Render recording requires measured common origin calibration')
                live_settings = json.loads(clients[0].call('getSettingsString'))
                recorder = Recorder(app.args.output, app.args.settings, app.args.map, calibration, live_settings,
                    getattr(app.args, 'episode_metadata_value', None),getattr(app.args,'run_intent',None))
                if hasattr(app,'control_latency_report'):app.control_latency_report(reset=True)
                recorder.meta['scene_geometry_reference'] = (
                    freeze_static_scene_source(recorder.path,app.args.reference,app.args.map)
                    if reference else None)
                if getattr(app.args,'run_intent',None):
                    intent=verify_intent(app.args.run_intent)
                    if intent.get('natural_scene_reference_path'):
                        recorder.meta['natural_scene_reference']=freeze_natural_scene_source(recorder.path,
                            intent['natural_scene_reference_path'],intent['run_id'])
                if getattr(app.args,'runtime_collision_export',False):
                    recorder.meta['runtime_export_started_ns']=time.time_ns()
                    recorder.meta['runtime_collision_export']=freeze_runtime_collision_source(
                        clients[0],recorder.path,app.args.map,recorder.meta.get('run_id'))
                    recorder.meta['runtime_export_completed_ns']=time.time_ns()
                recorder.meta['capture_counters'] = dict(attempted=0, committed=0,
                    label_queue_backpressure_cycles=0)
                imu_streams=[IMUStream(app.args.host,port,name,recorder.path,
                    getattr(app.args,'imu_hz',50.)) for name,_,port,_ in AGENTS]
                for stream in imu_streams:stream.start()
                if getattr(app.args,'labels','off')=='render':
                    from .live_labels import LiveLabels
                    labeler=LiveLabels(app.args.host,app.args.label_context,recorder.path,
                        deferred=getattr(app.args,'label_decode','online')=='offline')
                    recorder.meta.update(schema='hercules-continuous-render-v1',
                        requested_record_hz=app.args.record_hz,
                        synchronization='native LiDAR/state RPC precede canonical same-state RGB/labels/depth; paired scan is sampled latest-value, not a full-rate stream',
                        canonical_rgb='render/<frame>/<vehicle>_rgb.png',
                        label_decode_mode=getattr(app.args,'label_decode','online'),
                        label_storage='labels/<frame>/<vehicle>.npz; no overlay, review, or duplicate RGB',
                        imu_storage='observations/<vehicle>/imu.msgpack',
                        pose_input_source='none; native simulation ground truth is supervision only',
                        quality_gate=app.args.label_context['rules']['quality_gate'])
                    (recorder.path/'session.json').write_text(json.dumps(recorder.meta,indent=2))
            if labeler and not labeler.ready():
                recorder.meta['capture_counters']['label_queue_backpressure_cycles']+=1
                app.report('record','Label queue full (2); reducing capture rate, controls remain active')
                app.quit.wait(.05)
                continue
            if 'capture_started_ns' not in recorder.meta:
                recorder.meta['capture_started_ns']=time.time_ns()
            start = time.monotonic()
            recorder.meta['capture_counters']['attempted']+=1
            frame = dict(host_start_ns=time.time_ns(), keys=sorted(app.snapshot()))
            if labeler:
                # A receiver cannot use a scan acquired after the camera frame.
                # Sample the latest native update first; its chunks retain the
                # actual update poses/times for offline motion compensation.
                auxiliary={name:capture_auxiliary(client,name,camera,state_method)
                    for client,(name,camera,_,state_method) in zip(clients,AGENTS)}
                native=labeler.capture(recorder.count)
                if recorder.meta.get('rigid_vegetation_reference_path'):
                    rigid=native.get('rigid_vegetation',{})
                    if not rigid.get('healthy') or rigid.get('run_id')!=recorder.meta.get('run_id'):
                        raise ValueError('Same-state woody source physics changed or is incomplete')
                if recorder.meta.get('streamed_rock_journal_path'):
                    rocks=native.get('streamed_rock_state',{})
                    if not rocks.get('active') or not rocks.get('healthy') or rocks.get('run_id')!=recorder.meta.get('run_id'):
                        raise ValueError('Same-state streamed-rock journal is missing or unhealthy')
                    from uav_ugv_fusion.small_rock_policy import validate_streamed_policy
                    validate_streamed_policy(rocks,recorder.meta.get('small_rock_collision_policy','rigid'))
                    if not set(native.get('rigid_vegetation',{}).get('required_streamed_sources',[]))<={s['source_component'] for s in rocks['states']}:
                        raise ValueError('Dynamic woody source absent from lifecycle journal')
                frame.update(native_world_time=native['world_time_before'],
                    labels=f'labels/{recorder.count:06d}',render=f'render/{recorder.count:06d}',
                    world_paused=native['world_paused'],
                    render_request_rpc_monotonic_bounds_ns=native['host_rpc_monotonic_bounds_ns'],
                    render_arrival_wall_ns=native['arrival_wall_ns'])
                for client,(name,camera,_,state_method) in zip(clients,AGENTS):
                    frame[name]=dict(auxiliary[name],
                        canonical_rgb=f'render/{recorder.count:06d}/{name}_rgb.png',
                        capture_world_time=native['world_time_before'],
                        camera_capture=camera_capture_metadata(native,name))
            else:
                for client, (name, camera, _, state_method) in zip(clients, AGENTS):
                    frame[name] = capture(client, name, camera, state_method)
            frame['host_end_ns'] = time.time_ns()
            recorder.write_frame(frame)
            recorder.meta['capture_counters']['committed']=recorder.count
            app.report('record', f'REC {recorder.count} frames: {recorder.path}')
            app.quit.wait(max(0, 1 / app.args.record_hz - (time.monotonic() - start)))
    except Exception as exc:
        if recorder:
            finish(str(exc))
        app.record.clear()
        app.fail(f'Recorder: {exc}')
    finally:
        if recorder:
            finish()
        for client in clients:
            client.close()
