"""Independent UGV navigation and bounded, low-rate aerial assistance.

No label/depth reads or online map scoring. All map writes belong to this loop.
The aerial worker returns timestamped measurements, never a replacement grid.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from escort_perception import read_native_rgb
import hashlib
import io
import json
import math
from pathlib import Path
import queue
import struct
import threading
import time
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from teleop.rpc import RPC
from teleop.recording import parse_lidar_acquisition, camera_capture_metadata
from teleop.live_labels import request_snapshot
from uav_ugv_fusion.geometry import transform_points
from uav_ugv_fusion.surface_batch import BatchSurfaceReceiver
from uav_ugv_fusion.escort_navigation import GroundGrid, GroundRoute, GroundPathFollower
from uav_ugv_fusion.active_scout import Scout, TaskChannel, encode_observation, decode_observation, json_bytes
from uav_ugv_fusion.navigation_trace import NavigationTrace
from .ground_registration import encode_aerial_observation, receive_observation
from .cooperation_constraints import REFERENCE, TRANSLATION


def append(path, value):
    with Path(path).open('a') as f:
        f.write(json.dumps(value, ensure_ascii=False)+'\n')


def sensor_coverage(output, observation):
    """Summarize actual model input in native sensor coordinates at this exposure."""
    xyz = output['geometry']['points_sensor_m']
    meta = observation['lidar_acquisition']
    azimuth = np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]))
    elevation = np.rad2deg(np.arctan2(-xyz[:,2], np.hypot(xyz[:,0], xyz[:,1])))
    geometry = output['geometry']
    channels = meta['channels']
    return dict(response=observation.get('ground_sensor_response'),camera_hfov_deg=observation['camera_capture']['horizontal_fov_degrees'],
                lidar_hfov_deg=meta['horizontal_fov_deg'], lidar_vfov_deg=meta['vertical_fov_deg'],
                range_m=meta['range_m'], columns=meta['columns_per_sweep'], channels=channels,
                rgb_visible=int(geometry['rgb_visible'].sum()),
                channels_with_returns=int(np.count_nonzero(np.bincount(geometry['ray_index'] % channels))),
                min_elevation_deg=float(elevation.min()) if len(xyz) else None,
                max_elevation_deg=float(elevation.max()) if len(xyz) else None,
                returns=len(xyz), min_azimuth_deg=float(azimuth.min()) if len(xyz) else None,
                max_azimuth_deg=float(azimuth.max()) if len(xyz) else None,
                farthest_return_m=float(np.linalg.norm(xyz, axis=1).max()) if len(xyz) else None)


class AsyncTrace:
    def __init__(self, folder, goals, tolerance):
        self.trace=NavigationTrace(folder,goals,tolerance)
        self.queue=queue.Queue(8);self.dropped=0;self.error=None
        self.thread=threading.Thread(target=self.run,daemon=True,name='navigation_trace_writer');self.thread.start()
    def record(self, current):
        # Grids are immutable after publication, except path diagnostic metadata.
        try:self.queue.put_nowait(dict(current))
        except queue.Full:self.dropped+=1
    def run(self):
        try:
            while True:
                item=self.queue.get()
                if item is None:return
                self.trace.record(item)
        except Exception as exc:self.error=repr(exc)
    def finish(self):
        if self.thread.is_alive():self.queue.put(None,timeout=30)
        self.thread.join(30)
        if self.thread.is_alive():raise RuntimeError('Trace writer failed to stop')
        return dict(dropped=self.dropped,error=self.error)


def navigation_snapshot(client, template, folder, timeout=40):
    """Navigation-only RGB contract; reuse the worker RPC and bounded polling.

    Full supervised recording continues to use teleop.live_labels unchanged.
    The manifest is atomically published by UE after all buffers are saved.
    """
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=False)
    request=dict(template,output=str(folder),prepare_only=False)
    path=folder/'request.json';path.write_text(json.dumps(request))
    begin=time.perf_counter();rpc_before=time.monotonic_ns()
    client.call('simRunConsoleCommand','LabelAudit.Capture '+str(path))
    rpc_after=time.monotonic_ns();deadline=time.monotonic()+timeout
    manifest=folder/'snapshot.json'
    while not manifest.exists():
        if time.monotonic()>deadline:raise TimeoutError('Navigation RGB capture timed out')
        time.sleep(.002)
    result=json.loads(manifest.read_text())
    if not result.get('complete'):raise RuntimeError('Navigation RGB failed: '+str(result.get('error')))
    if (result.get('schema')!='hercules-navigation-rgb-v1' or not result.get('live_capture')
            or result.get('world_paused') or result['world_time_before']!=result['world_time_after']):
        raise ValueError('Invalid live navigation RGB contract')
    result['host_rpc_monotonic_bounds_ns']=[rpc_before,rpc_after]
    result['arrival_wall_ns']=time.time_ns()
    result['host_navigation_request_ms']=(time.perf_counter()-begin)*1000
    return result


def capture_rgb(client, template, name, folder, capture_lock, overview=False, fast_request=True):
    tick=time.perf_counter();timing={}
    # One native scan, including native per-chunk body poses and clocks. The
    # repeated vehicle/state/collision RPCs are already performed by control.
    lidar=client.call('getLidarData','LidarSensor1',name)
    timing['lidar_rpc_transport_ms']=(time.perf_counter()-tick)*1000
    parse_tick=time.perf_counter()
    observation=dict(lidar=lidar,lidar_acquisition=parse_lidar_acquisition(lidar))
    lidar['point_cloud']=np.asarray(lidar['point_cloud'],np.float64)
    timing['lidar_parse_array_ms']=(time.perf_counter()-parse_tick)*1000
    for key in ('capture_submit_ms','readback_ready_ms','readback_copy_ms','range_build_ms'):
        if key in observation['lidar_acquisition']:timing['lidar_source_'+key]=observation['lidar_acquisition'][key]
    timing['lidar_rpc_ms']=(time.perf_counter()-tick)*1000
    request=dict(template, navigation_rgb_only=True,navigation_raw_rgb=True,require_vehicle_sources=False)
    request['cameras']=[dict(c) for c in template['cameras'] if c['name']==name]
    if overview:
        request['cameras'].append(dict(name='Overview',vehicle_name='Husky1',camera_name='overview',width=640,height=360,fov=90,
            mount_position_cm=[-700,-600,500],mount_pitch_yaw_roll=[-25,40,0]))
    before=time.perf_counter()
    with capture_lock:
        timing['capture_lock_wait_ms']=(time.perf_counter()-before)*1000;before=time.perf_counter()
        snapshot=(navigation_snapshot(client,request,folder) if fast_request else request_snapshot('127.0.0.1',request,folder,timeout=40))
    timing['rgb_snapshot_ms']=(time.perf_counter()-before)*1000
    timing['rgb_engine_capture_ms']=1000*snapshot['capture_wall_seconds']
    timing['rgb_engine_complete_ms']=1000*snapshot['snapshot_wall_seconds']
    timing['rgb_deferred_readback_write_ms']=timing['rgb_engine_complete_ms']-timing['rgb_engine_capture_ms']
    timing['rgb_host_dispatch_poll_ms']=timing['rgb_snapshot_ms']-timing['rgb_engine_complete_ms']
    rpc_bounds=snapshot['host_rpc_monotonic_bounds_ns']
    timing['rgb_command_rpc_ms']=(rpc_bounds[1]-rpc_bounds[0])/1e6
    for key in ('readback_copy_ms','rgb_conversion_ms','rgb_write_ms'):
        if key in snapshot:timing['rgb_'+key if key=='readback_copy_ms' else key]=snapshot[key]
    if 'readback_ready_seconds' in snapshot:
        timing['rgb_gpu_ready_wait_ms']=(snapshot['readback_ready_seconds']-snapshot['capture_wall_seconds'])*1000
    observation['camera_capture']=camera_capture_metadata(snapshot,name)
    camera=next(c for c in snapshot['request']['cameras'] if c['name']==name)
    return {name:observation},snapshot,int(camera['pose_airlib_ns'])/1e9,timing


class GroundCapture(threading.Thread):
    """Exactly one prefetched observation; consumer grants the next capture."""
    def __init__(self,cfg,template,out,lock):
        super().__init__(daemon=True,name='ground_capture')
        self.cfg,self.template,self.out,self.lock=cfg,template,out,lock
        if cfg.get('prefetch_release_stage','take') not in ('take','after_predict','after_publish'):
            raise ValueError('prefetch_release_stage must be take, after_predict or after_publish')
        self.stop_event=threading.Event();self.ready=queue.Queue(1);self.permit=threading.Semaphore(1);self.error=None
    def run(self):
        client=RPC('127.0.0.1',41452,timeout=40);last_record=-np.inf
        try:
            for i in range(self.cfg['max_frames']):
                while not self.stop_event.is_set():
                    if self.permit.acquire(timeout=.1):break
                if self.stop_event.is_set():break
                start=time.perf_counter();wall=time.time_ns();folder=self.out/'captures'/f'{i:06d}'
                recording=self.cfg.get('record_overview',True) and time.monotonic()-last_record>=self.cfg.get('record_period_s',1.)
                observation,snapshot,stamp,timing=capture_rgb(client,self.template,'Husky1',folder,self.lock,recording,self.cfg.get('fast_navigation_capture',True))
                snapshot['request_start_wall_ns']=wall
                if recording:last_record=time.monotonic()
                self.ready.put((i,folder,observation,snapshot,stamp,timing,recording,start,wall))
        except Exception as exc:self.error=repr(exc)
        finally:client.close()
    def take(self):
        while True:
            if self.error:raise RuntimeError('Ground capture: '+self.error)
            try:
                item=self.ready.get(timeout=.1)
                if self.cfg.get('prefetch_release_stage','take')=='take':self.permit.release()
                return item
            except queue.Empty:
                if not self.is_alive():raise RuntimeError('Ground capture ended without an observation')
    def after_predict(self):
        if self.cfg.get('prefetch_release_stage','take')=='after_predict':self.permit.release()
    def after_publish(self):
        if self.cfg.get('prefetch_release_stage','take')=='after_publish':self.permit.release()
    def finish(self):
        self.stop_event.set();self.permit.release();self.join(45)
        if self.is_alive():raise RuntimeError('Ground capture failed to stop')


class AerialWorker(threading.Thread):
    def __init__(self,cfg,perception,origins,template,out,lock,controller):
        super().__init__(daemon=True,name='low_rate_aerial');self.cfg=cfg;self.perception=perception
        self.origins={'Drone1':origins['Drone1']};self.template=template;self.out=out;self.capture_lock=lock;self.controller=controller
        self.tasks=queue.Queue(1);self.results=queue.Queue(1);self.stop_event=threading.Event();self.error=None
        self.busy=threading.Event()
        self.scout=Scout(cfg['scout'],cfg['flight']);self.events=[]
        self.channel = controller.cooperation_channel
        self.air_gate = None
        self.reference_requested = threading.Event()
        if cfg.get('aircraft_assistance'):
            from .airborne_assistance import AirborneAssistance
            settings = cfg['aircraft_assistance']
            if self.channel is None or controller.escort is None or self.scout.local_gate is None:
                raise ValueError('Aircraft assistance requires the registered escort link and local observations')
            self.air_gate = AirborneAssistance(settings, cfg['ground']['grid_radius_m'], settings['payload'])
        self.stream=perception.torch.cuda.Stream(priority=0)
    def offer(self,item):
        if self.busy.is_set():return False
        self.busy.set()
        try:self.tasks.put_nowait(item);return True
        except queue.Full:self.busy.clear();return False
    def run(self):
        client=RPC('127.0.0.1',41451,timeout=40)
        workers=self.cfg.get('encoding_workers',4)
        encoder=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='aerial_encoding') if workers else None
        from semantic_video import SemanticRecorder
        semantic_recorder=SemanticRecorder(self.out,'uav') if self.cfg.get('record_semantic_fov') else None
        next_assessment = 0.
        poll_sequence = 0
        try:
            while not self.stop_event.is_set():
                if (self.air_gate and not self.busy.is_set() and not self.reference_requested.is_set()
                        and time.monotonic() >= next_assessment):
                    poll_sequence += 1
                    poll = struct.pack('!Q', poll_sequence)
                    if not self.channel.transfer(poll, 'air_to_ground', poll_sequence, self.stop_event,
                                                 kind='onboard_reference_poll'):
                        return
                    self.reference_requested.set()
                try:task=self.tasks.get(timeout=.2)
                except queue.Empty:continue
                if task is None:return
                if self.air_gate:
                    self.reference_requested.clear()
                    next_assessment = time.monotonic() + self.cfg['aerial_period_s']
                if self.channel:
                    i, stamp = REFERENCE.unpack(task)
                    if not self.channel.transfer(task, 'ground_to_air', i, self.stop_event):
                        return
                    message = None
                else:
                    i,stamp,message=task
                beacon = None
                if self.air_gate:
                    exchange = self.controller.escort
                    # Use a guidance message already on the aircraft at capture time.
                    with exchange.lock:
                        beacon = exchange.beacon
                start=time.perf_counter();folder=self.out/'air_captures'/f'{i:06d}'
                observations,snapshot,air_stamp,timing=capture_rgb(client,self.template,'Drone1',folder,self.capture_lock,fast_request=self.cfg.get('fast_navigation_capture',True))
                wire_stamp = air_stamp
                if self.channel:
                    camera = next(c for c in snapshot['request']['cameras'] if c['name'] == 'Drone1')
                    exposure_ns = int(camera['pose_airlib_ns'])
                    wire_stamp = self.channel.air_timestamp(exposure_ns)
                with self.perception.torch.cuda.stream(self.stream):
                    outputs,_,pt=self.perception.predict(observations,snapshot,self.origins,folder,register=False,sources=('uav',),defer_aerial_cloud=True)
                timing.update(pt);u=outputs['uav']
                if self.controller.escort:
                    own_pose = u['body_pose'].copy()
                    own_pose[:3,3] -= self.controller.origins['Drone1']
                    self.controller.escort.remember_air(i,own_pose)
                if semantic_recorder:
                    semantic_recorder.submit(u,i,air_stamp,snapshot,dict(task=message))
                u['send_gravity']=self.cfg.get('registration_guard',False)
                msg=message
                if self.air_gate:
                    beacon_stamp = None if beacon is None else beacon[2]
                    beacon_age = None if beacon is None else exchange.message_age(wire_stamp, beacon_stamp)
                    if beacon_age is not None and beacon_age > exchange.policy['max_message_age_s']:
                        beacon = None
                    acquisition = observations['Drone1']['lidar_acquisition']
                    scan_ns = max((int(c['stamp_end_ns']) for c in acquisition['chunks']), default=0)
                    ids, packet_value, signature = self.air_gate.select(u, scan_ns, air_stamp, i, own_pose, beacon)
                    packet_value.update(source_poll=poll_sequence, beacon_stamp_s=beacon_stamp,
                                        beacon_age_at_exposure_s=(beacon_age if beacon_age is not None
                                                                  and math.isfinite(beacon_age) else None))
                elif self.scout.local_gate is not None:
                    ids, packet_value, signature = self.scout.select_local_packet(
                        u, observations['Drone1']['lidar_acquisition'], air_stamp)
                planning_start=time.perf_counter()
                with self.controller.lock:catchup=dict(self.controller.catchup_status)
                plan=None
                if self.cfg['scout']['mode']=='local_survey':
                    detail=dict(reason='independent_aircraft_survey')
                else:
                    if catchup.get('active') and not self.cfg['scout'].get('forward_scout_enabled'):
                        target=u['body_pose'][:3,3].copy();detail=dict(reason='catchup_pauses_view_selection',selected=None)
                    else:target,detail=self.scout.plan(u,msg,air_stamp)
                    plan=dict(target=target.tolist(),yaw=detail.get('yaw') if detail.get('yaw') is not None else msg['yaw'],stamp=air_stamp,route_id=i,goal_index=msg['goal_index'])
                    if detail.get('rescue_request_id'):
                        plan['rescue_request_id']=detail['rescue_request_id']
                    if (detail.get('selected') or {}).get('route'):plan['route']=detail['selected']['route']
                    with self.controller.lock:
                        if self.controller.current is not None:self.controller.current['aerial_plan']=plan
                timing['view_planning_ms']=(time.perf_counter()-planning_start)*1000
                timing['view_command_ready_ms']=(time.perf_counter()-start)*1000
                if self.scout.local_gate is None:
                    ids=np.empty(0,int) if catchup.get('active') and not self.cfg['scout'].get('forward_scout_enabled') else np.arange(len(u['body']))
                    packet_value=None
                    if self.cfg['scout']['mode']=='decision' and len(ids):
                        from .decision_scout import observation_value
                        packet_value=observation_value(u,msg,air_stamp,self.scout.cfg)
                        if msg.get('acquisition_decision',{}).get('exploration') and packet_value.get('timely_supported_regions',0)>0:
                            packet_value.update(useful=True,reason='bounded_exploration_current_support')
                        if not packet_value['useful']:ids=np.empty(0,int)
                if self.cfg.get('camera_geometry_fallback') and not u['image_health']['healthy']:
                    ids=np.empty(0,int)
                reason='catchup_pauses_transfer'
                if packet_value is not None and not packet_value['useful']:reason='current_observation_not_worth_registration'
                wire=None;components={}
                timing['aerial_cloud_prepare_ms'] = 0.
                if len(ids):
                    if self.perception.registration_runtime.get('mode') == 'semantic_cloud':
                        from .semantic_registration import prepare_cloud
                        begin_cloud = time.perf_counter()
                        runtime = self.perception.registration_runtime
                        if runtime.get('receiver_derived_support'):
                            if not runtime.get('relative_position_yaw') or not self.cfg['simulation_constraints']['relative_position']['enabled']:
                                raise ValueError('Receiver-derived support requires a measured translation')
                            from .ground_registration import receiver_support_header
                            u['reg'] = receiver_support_header(u['gravity_body'])
                        else:
                            u['reg'] = prepare_cloud(u['body'], u['probability'], u['gravity_body'], runtime.get('cloud'))
                        timing['aerial_cloud_prepare_ms'] = (time.perf_counter()-begin_cloud)*1000
                    encode_start=time.perf_counter()
                    wire,components=encode_aerial_observation(u,ids,wire_stamp,i,
                        self.cfg['scout'].get('wire_codec','quant8_zlib'),encoder,
                        include_evidence=self.cfg.get('fusion',{}).get('navigation_evidence',{}).get('layered_enabled',False))
                    if self.channel:
                        wire = self.channel.observation_packet(wire, i, u['body_pose'])
                        components['relative_position_bytes'] = (TRANSLATION.size
                            if self.cfg['simulation_constraints']['relative_position']['enabled'] else 0)
                    timing['encode_ms']=(time.perf_counter()-encode_start)*1000
                    if not self.scout.allow_packet(len(wire),air_stamp):wire=None;reason='budget_rejected'
                    elif self.air_gate:
                        self.air_gate.sent = signature
                    elif self.scout.local_gate is not None:
                        self.scout.local_gate.last_sent = signature
                if self.channel:
                    append(self.out/'air_exposures.jsonl', dict(frame=i, exposure_ns=exposure_ns,
                           body_pose=u['body_pose'].tolist()))
                event=dict(frame=i,stamp=wire_stamp,ground_reference_stamp=stamp,
                    started_wall_ns=int((time.time()-(time.perf_counter()-start))*1e9),
                    transmitted_wall_ns=time.time_ns(),bytes=0 if wire is None else len(wire),
                    sha256=None if wire is None else hashlib.sha256(wire).hexdigest(),
                    points=len(ids) if wire is not None else 0,processed_points=len(u['body']),
                    timing=timing,aerial_wall_ms=(time.perf_counter()-start)*1000,scout=detail,
                    packet_value=packet_value,task=msg,image_health=u['image_health'],
                    execution_site='aerial_sender',wire_components=components,
                    prior_cost_estimate=dict(pipeline_s=self.scout.cfg.get('pipeline_allowance_s',1.5),
                        packet_bytes=self.scout.cfg.get('expected_packet_bytes',5000000.)))
                if self.cfg.get('audit_sensor_coverage'):
                    event['sensor_coverage'] = sensor_coverage(u, observations['Drone1'])
                if self.cfg.get('audit_packet_classes') and wire is not None:
                    if i < self.cfg['audit_packet_classes']:
                        folder_audit = self.out/'packet_audit'
                        folder_audit.mkdir(exist_ok=True)
                        labels = u['probability'][ids].argmax(axis=1).astype('uint8')
                        labels.tofile(folder_audit/f'{i:06d}_sender.u8')
                        body = np.ascontiguousarray(u['body'][ids],dtype='<f4')
                        event['sender_body_sha256'] = hashlib.sha256(body).hexdigest()
                self.events.append(event);append(self.out/'aerial_transmissions.jsonl',event)
                result=dict(identity=i,stamp=wire_stamp,ground_reference_stamp=stamp,
                    wire=wire,plan=plan,event=event,skip_reason=reason)
                while not self.stop_event.is_set():
                    try:self.results.put(result,timeout=.2);break
                    except queue.Full:continue
                # Input images are temporary; selected UGV navigation RGB is
                # already reused by recording. Keep only readable event hashes.
                import shutil
                shutil.rmtree(folder)
                self.busy.clear()
        except Exception as exc:self.error=repr(exc);self.controller.stop_event.set()
        finally:
            if encoder:encoder.shutdown(wait=True)
            if semantic_recorder:semantic_recorder.finish()
            client.close()


class GroundRegistrationWorker(threading.Thread):
    """One bound local reference and one wire packet; never blocks local maps."""
    def __init__(self,cfg,perception,sender,out,controller):
        super().__init__(daemon=True,name='ground_registration')
        self.cfg,self.perception,self.sender,self.out,self.controller=cfg,perception,sender,out,controller
        self.tasks=queue.Queue(1);self.results=queue.Queue(1);self.stop_event=threading.Event()
        self.busy=threading.Event();self.error=None;self.events=[]
        self.stream=perception.torch.cuda.Stream(priority=0)
    def offer(self,identity,ground,stamp,message):
        if self.busy.is_set() or self.sender.busy.is_set() or not self.results.empty():return False
        self.busy.set()
        self.tasks.put_nowait((identity,ground,stamp))
        request = (identity, stamp, message)
        if self.sender.channel:
            if message is not None:
                raise ValueError('Local survey received an unexpected ground task')
            self.sender.channel.bind_ground_exposure(identity, ground['body_pose'])
            request = REFERENCE.pack(identity, stamp)
            append(self.out/'ground_exposures.jsonl', dict(frame=identity, stamp=stamp,
                   body_pose=ground['body_pose'].tolist()))
        if not self.sender.offer(request):
            raise RuntimeError('Aerial admission changed during ground reference binding')
        return True
    def run(self):
        try:
            while not self.stop_event.is_set():
                try:identity,ground,stamp=self.tasks.get(timeout=.2)
                except queue.Empty:continue
                delivery=None
                while not self.stop_event.is_set():
                    if self.sender.error:raise RuntimeError('Aerial sender: '+self.sender.error)
                    try:delivery=self.sender.results.get(timeout=.2);break
                    except queue.Empty:continue
                if delivery is None:return
                if delivery['identity']!=identity or delivery['ground_reference_stamp']!=stamp:
                    raise ValueError('Ground reference does not match the received observation')
                event=dict(delivery['event']);event['timing']=dict(event['timing'])
                reg=dict(accepted=False,rejection_reasons=[delivery['skip_reason']]);placed=probability=context=observation=None
                wire=delivery.pop('wire')
                payload = wire
                relative_translation = None
                if wire is not None and self.sender.channel:
                    if not self.sender.channel.transfer(wire, 'air_to_ground', identity, self.stop_event):
                        return
                    event['receiver_ready_monotonic_ns'] = time.monotonic_ns()
                    payload, relative_translation = self.sender.channel.split_observation(wire)
                    event['relative_position_measurement_m'] = relative_translation
                tick=time.perf_counter();started=time.time_ns()
                observation_stamp = delivery['stamp']
                if wire is not None:
                    with self.perception.torch.cuda.stream(self.stream):
                        rec=receive_observation(self.perception,ground,payload,identity,delivery['stamp'],self.cfg,
                                                relative_translation=relative_translation)
                    if self.cfg.get('audit_packet_classes'):
                        event['received_wire_sha256'] = hashlib.sha256(wire).hexdigest()
                        if 'decoded_body_sha256' in rec:
                            event['decoded_body_sha256'] = rec['decoded_body_sha256']
                            labels = rec['probability'].argmax(axis=1).astype('uint8')
                            labels.tofile(self.out/'packet_audit'/f'{identity:06d}_receiver.u8')
                    observation_stamp = rec['stamp']
                    reg=rec['registration'];placed=rec['placed'];probability=rec['probability']
                    if self.controller.escort and reg['accepted']:
                        fit = reg.get('applied_t_ugv_body_uav_body',reg['candidate_t_ugv_body_uav_body'])
                        self.controller.escort.register_ground(identity,ground['body_pose'] @ fit)
                    context=rec.get('fusion_context')
                    observation=rec.get('observation')
                    event['timing'].update(rec['timing'])
                event.update(registration=reg,accepted=bool(reg['accepted']),
                    receiver_started_wall_ns=started,completed_wall_ns=time.time_ns(),
                    receiver_wall_ms=(time.perf_counter()-tick)*1000,
                    execution_site='aerial_sender_then_ground_receiver')
                event['wall_ms']=(event['completed_wall_ns']-event['started_wall_ns'])/1e6
                event['receiver_queue_ms']=(started-event['transmitted_wall_ns'])/1e6
                # This one completion gates admission of the next sender job.
                # Update cost priors only from complete delivered observations.
                if wire is not None:
                    for key,value in [('pipeline_allowance_s',event['wall_ms']/1000),('expected_packet_bytes',len(wire))]:
                        self.sender.scout.cfg[key]=.75*self.sender.scout.cfg.get(key,value)+.25*value
                event['next_cost_estimate']=dict(pipeline_s=self.sender.scout.cfg.get('pipeline_allowance_s',1.5),
                    packet_bytes=self.sender.scout.cfg.get('expected_packet_bytes',5000000.))
                self.events.append(event);append(self.out/'aerial_events.jsonl',event)
                result=dict(identity=identity,stamp=observation_stamp,ground_reference_stamp=stamp,
                    placed=placed,probability=probability,fusion_context=context,observation=observation,plan=delivery['plan'],event=event)
                while not self.stop_event.is_set():
                    try:self.results.put(result,timeout=.2);break
                    except queue.Full:continue
                self.busy.clear()
        except Exception as exc:
            self.error=repr(exc);self.controller.stop_event.set()


def record_rgb(folder,snapshot,out,index,controller,images=None):
    """Reuse the exact native navigation RGB; no second FOV render/RPC."""
    import shutil
    target=out/'overview_frames';target.mkdir(exist_ok=True)
    if images is None:
        shutil.copyfile(folder/'Overview_rgb.png',target/f'{index:06d}.png')
        shutil.copyfile(folder/'Husky1_rgb.png',target/f'{index:06d}_fov.png')
    else:
        images['Overview'].save(target/f'{index:06d}.png')
        images['Husky1'].save(target/f'{index:06d}_fov.png')
    cameras={}
    for c in snapshot['request']['cameras']:
        # Video reader expects local NED camera pose, unlike native UE metadata.
        if c['name'] not in ['Overview','Husky1']:continue
        p=np.asarray(c['position_cm'])/100*[1,1,-1]-controller.origins['Husky1']
        q=np.asarray(c['quaternion_xyzw'])*[-1,-1,1,1]
        cameras['fpv' if c['name']=='Overview' else 'front_center']=dict(time_stamp=int(c['pose_airlib_ns']),width=c['width'],height=c['height'],
            camera_position=dict(zip(['x_val','y_val','z_val'],map(float,p))),camera_orientation=dict(zip(['x_val','y_val','z_val','w_val'],map(float,q))))
    append(target/'timestamps.jsonl',dict(frame=index,wall_ns=snapshot['arrival_wall_ns'],request_start_wall_ns=snapshot['request_start_wall_ns'],
        simulation_s=int(snapshot['request']['cameras'][0]['pose_airlib_ns'])/1e9,cameras=cameras,banner_pixels=0,
        recording='Native same-callback navigation RGB reused; overview only at configured period'))


def record_cooperative_effect(out, identity, before, after, center, goal, path, cfg, event, version, publication_wall_ns):
    """Same current UGV update, with/without this delivered aerial packet.

    Runs after publication on a bounded worker. This is a local causal map/path
    comparison, not an independent successful ground-only drive.
    """
    import copy
    t=time.perf_counter()
    old=GroundGrid(before,center,cfg['ground']);new=copy.copy(after)
    old.planning_yaw = after.planning_yaw
    a=old.path(center,goal,cfg['goal_tolerance_m']);b=new.path(center,goal,cfg['goal_tolerance_m'])
    old_free,new_free=np.isfinite(old.cost),np.isfinite(new.cost)
    opened=(~old_free)&new_free;closed=old_free&(~new_free)
    changed=(old_free!=new_free)|(old_free&new_free&(np.abs(np.where(old_free,old.cost,0)-np.where(new_free,new.cost,0))>1e-4))
    fraction=lambda mask: int(mask.sum())
    length=lambda p:float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()) if len(p)>1 else 0.
    deviation=float(cKDTree(a).query(b)[0].max()) if len(a) and len(b) else None
    path_ij=old.indices(path) if len(path) else np.empty((0,2),int)
    path_ij=path_ij[old.inside(path_ij)]
    published_opened=int(opened[tuple(path_ij.T)].sum()) if len(path_ij) else 0
    if not len(a) and len(b):effect='path_became_available'
    elif len(a) and not len(b):effect='path_became_unavailable'
    elif deviation is not None and deviation>=.5:effect='candidate_route_changed'
    elif fraction(changed):effect='map_changed_without_large_route_change'
    else:effect='no_local_navigation_change'
    record=dict(identity=identity,map_version=version,air_stamp=event['stamp'],ground_reference_stamp=event['ground_reference_stamp'],
        consumed_wall_ns=event['consumed_wall_ns'],center=center.tolist(),goal=goal.tolist(),
        published_wall_ns=publication_wall_ns,
        changed_cells=fraction(changed),opened_cells=fraction(opened),closed_cells=fraction(closed),
        before_reachable=bool(len(a)),after_reachable=bool(len(b)),before_path_m=length(a),after_path_m=length(b),
        path_max_deviation_m=deviation,before_path=a.tolist(),after_path=b.tolist(),published_path=path.tolist(),
        navigation_effect=effect,path_length_change_m=length(b)-length(a) if len(a) and len(b) else None,
        published_path_points_in_newly_opened_cells=published_opened,
        newly_opened_path_xy=(old.origin+(path_ij[opened[tuple(path_ij.T)]]+.5)*old.cell).tolist() if len(path_ij) else [],
        rescue_request_id=(event.get('task') or {}).get('rescue_request',{}).get('id'),
        grid_evaluation_runs_after_publication=True,evaluation_wall_ms=(time.perf_counter()-t)*1000,
        limitation='Effect of this packet conditional on existing map, including earlier aerial packets; prediction changes are not physical truth')
    append(out/'cooperative_effects.jsonl',record)
    if (opened|closed).any() or (deviation is not None and deviation>=.5):
        folder=out/'effect_grids';folder.mkdir(exist_ok=True)
        np.savez(folder/f'{identity:06d}.npz',before_cost=old.cost,after_cost=after.cost,
            origin=old.origin,cell=old.cell,center=center,goal=goal,before_path=a,after_path=b,published_path=path)
    return {k:record[k] for k in ('identity','map_version','navigation_effect','opened_cells','closed_cells',
        'before_reachable','after_reachable','path_max_deviation_m','path_length_change_m')}


@contextmanager
def navigation_sensor_transport(cfg, car, out):
    """Install native scan transport before consumers start and restore it after they stop."""
    fast_capture = cfg.get('sensor_fast_transport', False)
    if not (fast_capture or cfg.get('atomic_lidar_transport', False)):
        yield
        return
    import tempfile
    from run_escort_navigation import save
    names = ['Husky1'] if cfg.get('ground_only') else ['Husky1', 'Drone1']
    links = []
    reset_errors = []
    space = tempfile.TemporaryDirectory(prefix='fusion_sensor_', dir='/dev/shm')
    directory = Path(space.name)
    try:
        if fast_capture:
            for kind in ('captures', 'air_captures'):
                (directory / kind).mkdir()
                link = out / kind
                link.symlink_to(directory / kind, target_is_directory=True)
                links.append(link)
        car.call('simRunConsoleCommand', 'SurfaceLidar.TransportDirectory ' + str(directory))
        if fast_capture:
            car.call('simRunConsoleCommand', 'SurfaceLidar.ReuseCapture ' + str(int(cfg.get('reuse_sensor_capture', False))))
            car.call('simRunConsoleCommand', 'SurfaceLidar.SingleChannelDepth ' + str(int(cfg.get('lidar_single_channel', False))))
        deadline = time.monotonic() + 10
        while not all((directory / (name + '.lidar')).is_file() for name in names):
            if time.monotonic() >= deadline:
                raise TimeoutError('Native binary scan publication did not start')
            time.sleep(.02)
        RPC.lidar_directory = directory
        yield
    finally:
        RPC.lidar_directory = None
        reset = ['SurfaceLidar.TransportDirectory ""']
        if fast_capture:
            reset += ['SurfaceLidar.SingleChannelDepth 0', 'SurfaceLidar.ReuseCapture 0']
        for command in reset:
            try:
                car.call('simRunConsoleCommand', command)
            except Exception as exc:
                reset_errors.append(repr(exc))
        for link in links:
            link.unlink(missing_ok=True)
        space.cleanup()
        save(out / 'sensor_transport.json', dict(mode='atomic_native_scan_tmpfs', cleaned=True,
             rgb_tmpfs=fast_capture, reset_errors=reset_errors,
             reuse_capture=cfg.get('reuse_sensor_capture', False), native_generation='unchanged rendered first surface'))


def run_online(cfg,mc,out,perception,origins,template,car,controller,goals,frames=None):
    from run_escort_navigation import save
    template=dict(template,navigation_reuse_camera=cfg.get('reuse_sensor_capture',False))
    from .evidence_fusion import create_receiver
    if (cfg.get('fusion') or {}).get('navigation_layers_only'):
        from .navigation_layers import ProjectedTerrainReceiver
        if cfg['scout']['mode'] != 'local_survey' or cfg['scout'].get('receiver_feedback') or cfg.get('record_cooperative_effects'):
            raise ValueError('This navigation receiver serves independent local survey without a joint semantic-map consumer')
        receiver = ProjectedTerrainReceiver(mc,cfg['fusion'],cfg['ground'])
    else:
        receiver = create_receiver(mc,cfg.get('fusion'))
    route=GroundRoute(config=cfg.get('route_memory'));lock=threading.Lock()
    from .navigation_value import NavigationValueAudit
    value_audit=NavigationValueAudit(cfg,mc,out) if cfg.get('record_navigation_value') else None
    deferred_value = cfg.get('defer_navigation_value', True)
    from .static_navigation import StaticGridMemory
    static_memory=StaticGridMemory(cfg.get('static_map',{}))
    if cfg.get('long_route',{}).get('enabled'):
        from .long_route import LongRoute
        route=LongRoute(cfg['long_route'])
    perception.fusion_context_enabled=bool(cfg.get('fusion'))
    perception.navigation_evidence_enabled=hasattr(receiver, 'bind_ground')
    from .scout_value import ValueLedger
    ledger=ValueLedger(cfg['scout']) if cfg.get('value_feedback') and not cfg.get('ground_only') else None
    perception.health_config=cfg.get('health',{});perception.rgb_gain=cfg.get('rgb_gain',1.)
    perception.configure_registration(cfg.get('registration_runtime',dict(mode='precise',backend='native')))
    diagnostics_saved=0;last_diagnostic=-np.inf;last_ledger_count=-1
    # Explicit initialization before concurrent inference. All models are read
    # only; one CUDA stream per side; tensor .cpu() fences its producer stream.
    if perception.dino is not None:perception.dino.cuda()
    for h in perception.heads.values():h.cuda()
    perception._semantic_cuda=True
    torch=perception.torch;torch.cuda.synchronize();ground_stream=torch.cuda.Stream(priority=-1)
    worker=None;registration_worker=None
    if not cfg.get('ground_only'):
        worker=AerialWorker(cfg,perception,origins,template,out,lock,controller);worker.start()
        registration_worker=GroundRegistrationWorker(cfg,perception,worker,out,controller);registration_worker.start()
        if controller.escort:
            controller.escort.start()
    capture_worker=GroundCapture(cfg,template,out,lock) if cfg.get('pipeline_capture',True) else None
    if capture_worker:capture_worker.start()
    recorder=ThreadPoolExecutor(max_workers=1,thread_name_prefix='rgb_recording');recording_jobs=[];record_drops=0
    from semantic_video import SemanticRecorder
    semantic_recorder=SemanticRecorder(out,'ugv') if cfg.get('record_semantic_fov') else None
    effect_writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='cooperative_effect') if cfg.get('record_cooperative_effects') else None
    effect_job=None;effect_drops=0;last_effect=None
    task_channel=TaskChannel(cfg['scout']) if worker and cfg['scout']['mode']!='local_survey' else None
    if frames is None:
        frames=[]
    comm=[];physical_audit_rows=[];begin=time.monotonic();last_air=-np.inf;last_record=-np.inf;video_index=0;last_scan=None;last_rgb=None;last_map_time=-np.inf
    try:
        for i in range(cfg['max_frames']):
            if controller.stop_event.is_set() or time.monotonic()-begin>=cfg['max_wall_s']:break
            loop_start=time.perf_counter();tick=loop_start;wall_start=time.time_ns();folder=out/'captures'/f'{i:06d}'
            if capture_worker:
                sequence,folder,observations,snapshot,stamp,timing,recording,tick,wall_start=capture_worker.take()
                if sequence!=i:raise RuntimeError('Ground capture ordering changed')
                timing['capture_wait_ms']=(time.perf_counter()-loop_start)*1000
            else:
                recording=cfg.get('record_overview',True) and time.monotonic()-last_record>=cfg.get('record_period_s',1.)
                observations,snapshot,stamp,timing=capture_rgb(car,template,'Husky1',folder,lock,recording,cfg.get('fast_navigation_capture',True))
                snapshot['request_start_wall_ns']=wall_start
            processing_start=time.perf_counter()
            observation=observations['Husky1'];metadata=observation['lidar_acquisition'];scan=metadata.get('scan_sequence')
            scan_end_ns=max(int(chunk['stamp_end_ns']) for chunk in metadata['chunks'])
            scan_stamp=scan_end_ns/1e9
            scan_id=int(scan) if scan is not None else scan_end_ns
            with torch.cuda.stream(ground_stream):
                outputs,_,pt=perception.predict(observations,snapshot,origins,folder,register=False,sources=('ugv',),prepare_registration=False)
            if capture_worker:capture_worker.after_predict()
            timing.update(pt);g=outputs['ugv'];t=time.perf_counter()
            now=max(stamp,last_map_time);events=[]
            if effect_job is not None and effect_job.done():
                last_effect=effect_job.result();effect_job=None
                if ledger:ledger.feedback(last_effect)
            if cfg.get('working_map_radius_m'):
                r=float(cfg['working_map_radius_m']);xy=g['body_pose'][:2,3]
                receiver.set_working_window(now,(xy-r,xy+r),prune_step_m=cfg.get('working_map_prune_step_m',2.))
            timing['map_window_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
            # Drain at most one completed result. An aerial worker never mutates
            # the map or publishes a grid, so it cannot overwrite a newer UGV map.
            result=None;effect_before=None
            if worker:
                try:result=registration_worker.results.get_nowait()
                except queue.Empty:result=None
                if result:
                    event=result['event'];event['consumed_wall_ns']=time.time_ns()
                    comm.append(event)
                    if ledger:ledger.completed(event)
                    with controller.lock:
                        if controller.current is not None and result['plan'] is not None:
                            current_plan=controller.current.get('aerial_plan')
                            if current_plan is None or result['plan']['stamp']>current_plan['stamp']:
                                controller.current['aerial_plan']=result['plan']
            context_kw={'context':g.get('fusion_context')} if cfg.get('fusion') else {}
            if hasattr(receiver, 'bind_ground'):
                receiver.bind_ground(g, scan_stamp)
            events.append(receiver.ingest(g['world'],g['probability'],0,scan_id,scan_stamp,now=now,**context_kw))
            if value_audit and not deferred_value:
                audit_tick=time.perf_counter();value_audit.ingest(g,scan_id,scan_stamp,now)
                timing['value_shadow_ingest_ms']=(time.perf_counter()-audit_tick)*1000
            if result is not None and result['placed'] is not None:
                if effect_writer and (effect_job is None or effect_job.done()):
                    if effect_job is not None:
                        last_effect=effect_job.result()
                        if ledger:ledger.feedback(last_effect)
                    effect_tick=time.perf_counter()
                    effect_before=receiver.navigation_snapshot(now,GroundGrid.bounds(g['body_pose'][:3,3],cfg['ground']),cfg['ground']['class_cost'])
                    timing['cooperative_effect_snapshot_ms']=(time.perf_counter()-effect_tick)*1000
                elif effect_writer:effect_drops+=1
                context_kw={'context':result.get('fusion_context')} if cfg.get('fusion') else {}
                if hasattr(receiver,'bind_ground') and cfg.get('fusion',{}).get('navigation_evidence',{}).get('layered_enabled'):
                    context_kw['registration_residual_m']=result['event']['registration'].get('plane_median_m')
                    context_kw['observation']=result.get('observation')
                result['event']['map_event']=receiver.ingest(result['placed'],result['probability'],1,result['identity'],result['stamp'],now=now,**context_kw)
                if worker.channel:
                    result['event']['map_observation_stamp'] = result['stamp']
            last_map_time=now
            timing['map_ingest_ms']=(time.perf_counter()-t)*1000-timing.get('cooperative_effect_snapshot_ms',0.);t=time.perf_counter()
            snap=receiver.navigation_snapshot(now,GroundGrid.bounds(g['body_pose'][:3,3],cfg['ground']),cfg['ground']['class_cost'])
            ego_rule=cfg.get('fusion',{}).get('aerial_ego_echo')
            if ego_rule and 'aerial_projection_receipt' in snap:
                from .observation_terrain import ego_at_exposure
                own=ego_at_exposure(controller.records,snap['aerial_projection_receipt']['stamp_s'],ego_rule['max_bracket_s'])
                if own is not None:
                    snap['air_ego_exposure']=(own,ego_rule)
            corridor = cfg['ground'].get('low_vegetation', {}).get('woody_sections', {}).get('route_corridor')
            route_version = None
            if corridor:
                with controller.lock:
                    prior = controller.current
                    if (prior is not None and prior['goal_index'] == controller.goal_index and
                            0 <= stamp - prior['stamp'] <= corridor['max_age_s']):
                        snap['vegetation_route'] = prior['path']
                        route_version = prior['version']
            if cfg['ground'].get('subcell_obstacle_clearance'):
                snap['recent_navigation_hits'] = (g['world'], np.asarray(g['probability']).argmax(axis=1))
            if cfg['ground'].get('continuous_ramp_ground'):
                from .navigation_evidence import native_ray_groups
                snap['ramp_observation']=dict(world=g['world'], ray_groups=native_ray_groups(
                    observation,g['geometry'],origins['Husky1']))
            timing['local_snapshot_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
            if result is not None and snap.get('layered_evidence'):
                rows=snap['source_evidence']
                chosen=(rows['source']==1)&(rows['observation_ids']==result['identity'])
                xyz=rows['points_world'][chosen];delta=xyz[:,:2]-g['body_pose'][:2,3]
                forward=(delta@g['body_pose'][:2,0]>=0)&(np.linalg.norm(delta,axis=1)<=30.)
                def keyset(points):
                    values=np.ascontiguousarray(np.floor(points/.2).astype(np.int64))
                    return np.unique(values.view(np.dtype((np.void,values.dtype.itemsize*3))).ravel())
                remote_keys=keyset(xyz[forward]);local_keys=keyset(g['world'])
                map_event=result['event'].get('map_event',{})
                append(out/'forward_delivery.jsonl',dict(frame=i,air_identity=int(result['identity']),
                    ground_stamp=now,air_stamp=result['stamp'],age_s=now-result['stamp'],
                    map_action=map_event.get('action'),map_writes=map_event.get('writes'),
                    surviving_packet_source_rows=int(chosen.sum()),surviving_forward_voxels=len(remote_keys),
                    surviving_forward_current_scan_blind_voxels=int((~np.isin(remote_keys,local_keys)).sum()),
                    visibility=map_event.get('visibility'),
                    scope='Retained registered source evidence ahead within30m; .2m voxels absent from current UGV LiDAR. Predicted observations, semantic accuracy evaluated only by offline labels.'))
                timing['forward_delivery_measurement_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
            elif result is not None and result.get('placed') is not None:
                xyz=result['placed'];delta=xyz[:,:2]-g['body_pose'][:2,3]
                ahead=(delta@g['body_pose'][:2,0]>=0)&(np.linalg.norm(delta,axis=1)<=30.)
                def packed_keys(points):
                    a=np.ascontiguousarray(np.floor(points/.2).astype(np.int64))
                    return np.unique(a.view(np.dtype((np.void,a.dtype.itemsize*3))).ravel())
                remote=packed_keys(xyz[ahead]);local=packed_keys(g['world'])
                append(out/'forward_delivery.jsonl',dict(frame=i,air_identity=int(result['identity']),ground_stamp=now,
                    air_stamp=result['stamp'],age_s=now-result['stamp'],registered_forward_voxels=len(remote),
                    registered_forward_current_scan_blind_voxels=int((~np.isin(remote,local)).sum()),
                    scope='Registered packet ahead within30m; .2m voxels absent from current UGV scan, before map association. Accuracy and route benefit scored separately.'))
                timing['forward_delivery_measurement_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
            timing.update({'map_last_'+k:v for k,v in receiver.last_timing_ms().items()})
            if cfg.get('profile_grid') and i==5:
                import cProfile,pstats
                np.savez(out/'profile_grid_input.npz',**snap,center=g['body_pose'][:3,3])
                profile=cProfile.Profile();grid=profile.runcall(GroundGrid,snap,g['body_pose'][:3,3],cfg['ground'])
                with (out/'grid_profile.txt').open('w') as stream:pstats.Stats(profile,stream=stream).sort_stats('cumulative').print_stats(35)
            elif cfg.get('camera_geometry_fallback') and not g['image_health']['healthy']:
                fallback_snapshot=dict(points_world=g['world'],probability=g['probability'])
                grid=GroundGrid(fallback_snapshot,g['body_pose'][:3,3],dict(cfg['ground'],geometry_only=True))
                grid.stages['camera_degraded']=np.ones_like(grid.blocked)
            else:
                from .navigation_evidence import evidence_grid
                grid=evidence_grid(snap,g['body_pose'][:3,3],cfg['ground'])
            raw_grid_for_effect=grid
            if effect_before is not None and cfg.get('static_map',{}).get('enabled'):
                import copy
                raw_grid_for_effect=copy.copy(grid)
                raw_grid_for_effect.cost=grid.cost.copy()
            if grid.has_local_surfaces:
                grid=static_memory.apply(grid,stamp,cfg['ground'])
                if cfg.get('surveyed_grid'):
                    from .surveyed_grid import apply_survey
                    grid=apply_survey(grid,cfg['surveyed_grid'])
            timing['local_ground_grid_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
            index=min(controller.goal_index,len(goals)-1)
            route_kw={'now':stamp} if cfg.get('long_route',{}).get('enabled') else {}
            if grid.mppi is not None or getattr(grid, 'travel_time_config', None) or cfg.get('long_route', {}).get('departure_cost'):
                pose = g['body_pose']
                grid.planning_yaw = math.atan2(pose[1, 0], pose[0, 0])
                raw_grid_for_effect.planning_yaw = grid.planning_yaw
                if cfg['ground'].get('actuation_aware_path_score'):
                    with controller.lock:
                        velocity, state_stamp = getattr(controller,'planning_odometry',(0.,now))
                    grid.planning_speed_m_s = velocity
                    grid.planning_map_age_s = max(0.,state_stamp-now)
            path=route.plan(grid,g['body_pose'][:3,3],goals[index],cfg['goal_tolerance_m'],**route_kw)
            grid.path_diagnostics['planning_start_xy_m'] = g['body_pose'][:2,3].tolist()
            if cfg.get('long_route',{}).get('supported_shortcut'):
                from .supported_route import offer
                car_pose=g['body_pose']
                car_yaw=math.atan2(car_pose[1,0],car_pose[0,0])
                path,choice=offer(grid,car_pose[:2,3],car_yaw,goals[index],path,cfg)
                if choice:
                    grid.path_diagnostics.update(supported_shortcut=choice,route_reason='supported_station_shortcut',
                                                 reachable=True,local_subgoal_only=False,local_subgoal_xy=goals[index].tolist())
                    route.local.path=path.copy()
                    route.local.goal=np.asarray(goals[index]).copy()
            if 'aerial_projection_receipt' in snap:
                receipt = snap['aerial_projection_receipt']
                grid.aerial_receipt = receipt
                grid.path_diagnostics['aerial_projection'] = receipt
                if hasattr(grid, 'without_previous'):
                    grid.without_previous.aerial_receipt = {k:v for k,v in receipt.items() if not k.startswith('previous_')}
            grid.path_diagnostics['static_map']=getattr(grid,'static_diagnostics',{})
            if cfg.get('fusion',{}).get('navigation_evidence',{}).get('layered_enabled'):
                from .navigation_evidence import review_path_cut
                reviewed=review_path_cut(grid,g['body_pose'][:3,3],goals[index],path,cfg['goal_tolerance_m'])
                path=reviewed['path'];grid.review_regions=reviewed['regions']
                grid.path_diagnostics.update(evidence_review=reviewed['diagnostics'])
            if not len(path) and 'camera_degraded' in grid.stages:
                path=grid.supported_frontier(g['body_pose'][:3,3],goals[index])
            if mc.get('ground_sensor_model') == 'camera_visible_lidar' and not len(g['body']):
                path = np.empty((0, 2))
                grid.path_diagnostics.update(route_reason='no_camera_visible_returns', reachable=False)
            if corridor:
                grid.path_diagnostics['vegetation_route_version'] = route_version
            if cfg.get('physical_footprint_audit'):
                from physical_footprint_audit import sample_grid
                physical_audit_rows.extend(sample_grid(grid,g['body_pose'][:3,3],i,cfg))
            timing['local_path_search_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
            # The grid already fitted local terrain. Reuse its supported nearby
            # ground instead of repeating lower_surface over the full scan.
            centers=grid.origin+(np.indices(grid.cost.shape).transpose(1,2,0)+.5)*grid.cell
            near=(np.linalg.norm(centers-g['body_pose'][:2,3],axis=2)<2)&grid.stages.get('terrain_support',False)
            z=float(-np.median(grid.stages['terrain_height'][near])) if np.any(near) else float(g['body_pose'][2,3]+.35)
            publication=controller.publish(grid,path,z,stamp,index)
            if value_audit and not deferred_value:
                audit_tick=time.perf_counter();value_audit.offer(g,now,raw_grid_for_effect,path,goals[index],index,publication)
                timing['value_shadow_snapshot_ms']=(time.perf_counter()-audit_tick)*1000
            if capture_worker:capture_worker.after_publish()
            if value_audit and deferred_value:
                audit_tick = time.perf_counter()
                value_audit.submit(g,scan_id,scan_stamp,now,raw_grid_for_effect,path,goals[index],index,publication)
                timing['value_shadow_submit_ms'] = (time.perf_counter()-audit_tick)*1000
            forward_msg=None
            if task_channel and cfg['scout'].get('forward_scout_enabled'):
                latest=controller.records[-1] if controller.records else {}
                forward_msg=task_channel.update(g['body_pose'][:3,3],math.atan2(g['body_pose'][1,0],g['body_pose'][0,0]),
                    goals[index],path,stamp,index,snapshot={'navigation_grid':grid},
                    measured_speed=latest.get('ground_speed_m_s',0.))
                controller.update_scout_task(publication, forward_msg)
            published=publication['published_wall_ns'];timing['local_path_published_ms']=(time.perf_counter()-tick)*1000
            timing['publish_ms']=(time.perf_counter()-t)*1000
            if effect_before is not None:
                effect_job=effect_writer.submit(record_cooperative_effect,out,result['identity'],effect_before,raw_grid_for_effect,
                    g['body_pose'][:3,3].copy(),goals[index].copy(),path.copy(),cfg,result['event'],publication['version'],published)
            air_due = worker and (worker.reference_requested.is_set() if worker.air_gate
                                  else time.monotonic()-last_air >= cfg.get('aerial_period_s', 6.))
            if air_due and not worker.busy.is_set() and not registration_worker.busy.is_set():
                # Feedback requested only at aerial cadence. No full map export
                # or task serialization lies on each ground iteration.
                feedback_start=time.perf_counter()
                if cfg['scout']['mode']=='decision':feedback={'navigation_grid':grid}
                else:
                    feedback=receiver.snapshot(now,xy_bounds=GroundGrid.bounds(g['body_pose'][:3,3],cfg['ground'])) if cfg['scout'].get('receiver_feedback',False) else None
                msg=forward_msg
                if msg is None and task_channel is not None:
                    msg=task_channel.update(g['body_pose'][:3,3],math.atan2(g['body_pose'][1,0],g['body_pose'][0,0]),
                        goals[index],path,stamp,index,snapshot=feedback)
                allow=True
                if ledger:
                    decision=ledger.decide(msg,stamp)
                    if cfg.get('camera_geometry_fallback') and not g['image_health']['healthy']:
                        decision.update(allow=False,reason='ground_camera_unavailable_for_registration')
                    msg=dict(msg,acquisition_decision=decision)
                    allow=decision['allow']
                    append(out/'acquisition_decisions.jsonl',dict(frame=i,stamp=stamp,position=g['body_pose'][:3,3].tolist(),**decision))
                # Flight may use the route message. A locally gated sender
                # also gets sampling opportunities with an empty ground path.
                opportunity = worker.scout.local_gate is not None or (
                    allow and (cfg['scout']['mode']!='decision' or msg.get('decision_targets')))
                request_info = None
                if cfg.get('path_support_request'):
                    from .path_support_request import request_decision
                    request_info = request_decision(grid, path, g['body_pose'][:2,3], now,
                        cfg['path_support_request'], cfg['tracking']['speed_envelope'], cfg['ground']['car_radius_m'])
                    opportunity = opportunity and request_info['request']
                offered = opportunity and registration_worker.offer(i,g,stamp,msg)
                if offered and ledger and allow:
                    ledger.started(i,msg,decision,stamp)
                if request_info is not None:
                    append(out/'assistance_requests.jsonl',dict(frame=i,stamp=stamp,offered=bool(offered),**request_info))
                last_air=time.monotonic()
                timing['task_feedback_ms']=(time.perf_counter()-feedback_start)*1000
            if recording:
                t=time.perf_counter()
                if semantic_recorder:
                    semantic_recorder.submit(g,i,stamp,snapshot,dict(goal_index=index,map_version=publication['version'],
                        path_available=bool(len(path)),task=forward_msg))
                for job in recording_jobs:
                    if job.done():job.result()
                recording_jobs=[job for job in recording_jobs if not job.done()]
                if len(recording_jobs)<2:
                    cameras={c['name']:c for c in snapshot['request']['cameras']}
                    images={'Husky1':g['decoded_rgb'],'Overview':read_native_rgb(folder,'Overview',cameras['Overview'])}
                    recording_jobs.append(recorder.submit(record_rgb,folder,snapshot,out,video_index,controller,images));video_index+=1
                else:record_drops+=1
                last_record=time.monotonic();timing['record_reuse_ms']=(time.perf_counter()-t)*1000
            rec=dict(frame=i,time=stamp,request_wall_ns=wall_start,published_wall_ns=published,finished_wall_ns=time.time_ns(),timing=timing,
                scan_sequence=scan,scan_identity=scan_id,fresh_scan=scan_id!=last_scan,scan_end_s=scan_stamp,
                rgb_stamp_s=stamp,fresh_rgb=stamp!=last_rgb,map_time_s=now,scan_age_at_rgb_s=stamp-scan_stamp,
                points=len(g['world']),rays=len(observation['lidar']['point_cloud'])//3,columns=metadata['observed_columns'],
                image_health=g['image_health'],geometry_fallback=bool(cfg.get('camera_geometry_fallback') and not g['image_health']['healthy']),
                grid_summary=dict(raw_blocked=int(grid.stages['raw_blocked'].sum()),steep=int(grid.stages['steep'].sum()),inflated=int((~np.isfinite(grid.cost)).sum()),hard_sources=grid.hard_source_counts.sum(axis=(1,2)).tolist()),
                goal_index=index,path_points=len(path),path_diagnostics=publication['path_diagnostics'],events=events,
                map_version=publication['version'],recorded=recording,wall_ms=(time.perf_counter()-tick)*1000,processing_ms=(time.perf_counter()-processing_start)*1000,
                input_hashes=dict(bgra8=hashlib.sha256((folder/'Husky1_rgb.bgra8').read_bytes()).hexdigest(),
                    xyz=hashlib.sha256(np.asarray(observation['lidar']['point_cloud'],np.float32).tobytes()).hexdigest()))
            if cfg.get('audit_sensor_coverage'):
                rec['sensor_coverage'] = sensor_coverage(g, observation)
            if hasattr(receiver.lib,'surface_working_stats'):rec['map_storage']=receiver.storage(now)
            if last_effect is not None:rec['previous_cooperative_effect']=last_effect
            # RSS includes models, Python, indexes and asynchronous workers;
            # the native arena count alone is not a process memory estimate.
            with open('/proc/self/status') as status:
                rec['process_memory_kib']={a[0].rstrip(':'):int(a[1]) for line in status
                    if (a:=line.split()) and a[0] in ('VmRSS:','VmHWM:')}
            if cfg.get('diagnostic_samples') and diagnostics_saved<cfg.get('diagnostic_samples',0) and stamp-last_diagnostic>=cfg.get('diagnostic_period_s',8.):
                diag=out/'diagnostic';diag.mkdir(exist_ok=True)
                np.savez(diag/f'{i:06d}.npz',**snap,center=g['body_pose'][:3,3],own_xyz=g['world'],own_probability=g['probability'],goal=goals[index])
                g['decoded_rgb'].save(diag/f'{i:06d}.jpg')
                diagnostics_saved+=1;last_diagnostic=stamp
            if ledger and len(ledger.observations)!=last_ledger_count:
                save(out/'value_feedback.json',ledger.observations);last_ledger_count=len(ledger.observations)
            import shutil
            shutil.rmtree(folder)
            if (i+1)%int(cfg.get('native_gc_every_frames',12))==0:
                gc_tick=time.perf_counter()
                with lock:car.call('simRunConsoleCommand','obj gc')
                rec['timing']['periodic_gc_ms']=(time.perf_counter()-gc_tick)*1000
            rec['finished_wall_ns']=time.time_ns()
            rec['iteration_wall_ms']=(time.perf_counter()-loop_start)*1000
            frames.append(rec);append(out/'online_frames.jsonl',rec);last_scan=scan_id;last_rgb=stamp
            if i%10==0:print(json.dumps(dict(stage='online_navigation',frame=i,goal=index,path_points=len(path),wall_ms=rec['wall_ms'])),flush=True)
            controller.stop_event.wait(max(0,cfg.get('semantic_every_s',0)-(time.perf_counter()-tick)))
    finally:
        controller.stop_event.set()
        if controller.escort:
            controller.escort.join(5)
            if controller.escort.is_alive():
                raise RuntimeError('Escort message exchange failed to stop')
        if worker:worker.stop_event.set()
        if registration_worker:registration_worker.stop_event.set()
        if capture_worker:
            capture_worker.finish()
            save(out/'ground_capture_worker.json',dict(error=capture_worker.error,joined=True,prefetch_capacity=1,
                release_stage=cfg.get('prefetch_release_stage','take')))
        recorder.shutdown(wait=True)
        for job in recording_jobs:job.result()
        if semantic_recorder:semantic_recorder.finish()
        if effect_writer:
            effect_writer.shutdown(wait=True)
            if effect_job is not None:
                last_effect=effect_job.result()
                if ledger:ledger.feedback(last_effect)
            if ledger:save(out/'value_feedback.json',ledger.observations)
            save(out/'effect_writer.json',dict(dropped=effect_drops,max_pending=1))
        save(out/'recording_worker.json',dict(frames=video_index,dropped=record_drops,pending_capacity=2))
        controller.stop_event.set()
        if worker:
            worker.stop_event.set();worker.join(60)
            save(out/'aerial_worker.json',dict(error=worker.error,joined=not worker.is_alive(),events=worker.events,
                bounded_input_queue=1,bounded_result_queue=1))
            if worker.is_alive():raise RuntimeError('Aerial worker failed to stop')
            registration_worker.join(60)
            save(out/'ground_registration_worker.json',dict(error=registration_worker.error,
                joined=not registration_worker.is_alive(),events=len(registration_worker.events),bounded_input_queue=1,bounded_result_queue=1))
            if registration_worker.is_alive():raise RuntimeError('Ground registration worker failed to stop')
        controller.join(45)
        if controller.is_alive():raise RuntimeError('Ground controller failed to stop before post-run audit')
        if controller.trace and hasattr(controller.trace,'finish'):save(out/'trace_writer.json',controller.trace.finish())
        if value_audit:value_audit.finish()
    records=controller.records
    result=dict(status='completed' if controller.goal_index==len(goals) and not controller.error else 'bounded_run_ended',
        controller_error=controller.error,worker_error=(worker.error or registration_worker.error) if worker else None,goals_reached=controller.goal_index,goals_total=len(goals),
        frames=len(frames),control_updates=len(records),goal_events=controller.goal_events,wall_seconds=time.monotonic()-begin,
        ground_only=bool(cfg.get('ground_only')),online_evaluation=bool(effect_writer),
        online_evaluation_kind='bounded_prediction_only_counterfactual' if effect_writer else None,
        ground_truth_evaluation=False,semantics_labels_used_for_navigation=False,
        travel_m={'ground':float(np.linalg.norm(np.diff(np.array([r['ground'] for r in records]),axis=0),axis=1).sum()) if len(records)>1 else 0.},
        limitations=['Independent closed-loop trial; small sample, same seen scene, no full-world traversability GT',
                     'Simulation odometry; sensor clocks and wall clocks reported separately',
                     'Low-rate sampled video, 1x wall-clock presentation; RGB and native LiDAR retain distinct times'])
    save(out/'result.json',result);save(out/'frames.json',frames)
    if cfg.get('physical_footprint_audit'):
        # Frozen prediction samples are queried only after the control threads
        # have stopped. No returned world geometry can reach a navigation grid.
        from physical_footprint_audit import evaluate
        try:
            evaluate(car,physical_audit_rows,cfg,out,out.name,
                     air_positions=[r['air'] for r in controller.records if r.get('air') is not None])
        except Exception as exc:
            save(out/'physical_footprint_failure.json',dict(error=repr(exc),samples=physical_audit_rows))
    sent=[] if worker is None else worker.events
    completed=[] if worker is None else registration_worker.events
    consumed_ids={x['frame'] for x in comm}
    requests = escort_bytes = 0
    if worker and worker.channel and worker.channel.trace.is_file():
        with worker.channel.trace.open() as stream:
            totals = {}
            for row in map(json.loads,stream):
                if row['complete']:
                    totals[row['kind']] = totals.get(row['kind'],0) + row['bytes']
            requests = totals.get('reference',0)
            escort_bytes = totals.get('escort_guidance',0) + totals.get('escort_feedback',0)
    save(out/'communication.json',dict(events=comm,emitted_events=completed,
        application_bytes=sum(x['bytes'] for x in sent)+requests+escort_bytes,ground_reference_request_bytes=requests,
        escort_control_bytes=escort_bytes,
        consumed_application_bytes=sum(x['bytes'] for x in comm),
        unconsumed_application_bytes=sum(x['bytes'] for x in sent if x['frame'] not in consumed_ids),
        aerial_compute_wall_ms=sum(x['aerial_wall_ms'] for x in sent),
        receiver_compute_wall_ms=sum(x['receiver_wall_ms'] for x in completed),
        sender_events=sent,
        ground_to_air_task_bytes=0 if task_channel is None else task_channel.bytes,
        ground_to_air_tasks=[] if task_channel is None else task_channel.events,
        ground_only=bool(cfg.get('ground_only')),ground_updates_wait_for_aerial=False))
    return result


def controller_map_at(controller, current, position, yaw, stamp, speed=0.):
    """Bind this car sample to a valid grid and a path on that exact publication."""
    import copy
    from .escort_navigation import segment_clear
    while current is not None:
        grid = current['grid']
        deadline = getattr(grid, 'previous_expires_at_s', None)
        expired = deadline is not None and stamp > deadline
        goal_index = controller.goal_index
        if not expired and goal_index == current['goal_index']:
            return current
        grid = copy.copy(grid.without_previous if expired else grid)
        grid.planning_yaw = yaw
        if controller.cfg.get('ground',{}).get('actuation_aware_path_score'):
            grid.planning_speed_m_s = speed
            grid.planning_map_age_s = max(0.,stamp-current['stamp'])
        from .long_route import departure_grid, open_side_path
        goal = controller.goals[goal_index]
        search = departure_grid(grid, position, goal, controller.cfg.get('long_route', {}).get('departure_cost'))
        path = search.path(position, goal, controller.cfg['goal_tolerance_m'])
        path = open_side_path(search, grid, position, goal, controller.cfg['goal_tolerance_m'],
                              path, controller.cfg.get('long_route', {}).get('open_side'))
        if search is not grid:
            grid.path_diagnostics = dict(search.path_diagnostics, departure_cost_applied=True)
        grid.path_diagnostics['planning_start_xy_m'] = np.asarray(position[:2]).tolist()
        if controller.cfg.get('long_route',{}).get('supported_shortcut'):
            from .supported_route import offer
            path,choice=offer(grid,position,yaw,goal,path,controller.cfg)
            if choice:
                grid.path_diagnostics.update(supported_shortcut=choice,route_reason='supported_station_shortcut',
                                             reachable=True,local_subgoal_only=False,local_subgoal_xy=np.asarray(goal).tolist())
        if hasattr(grid, 'aerial_receipt'):
            grid.path_diagnostics['aerial_projection'] = grid.aerial_receipt
        if expired:
            if len(path):
                line = np.vstack((position[:2],path))
                for a,b in zip(line[:-1],line[1:]):
                    if not segment_clear(grid,a,b):
                        path = np.empty((0,2))
                        grid.path_diagnostics.update(reachable=False, route_reason='expired_path_clearance')
                        break
            grid.path_diagnostics.update(previous_expired_from_version=current['version'],
                                         previous_deadline_s=deadline, checked_at_s=stamp)
        published = controller.publish(grid, path, current['ground_z'], current['stamp'], goal_index, expected=current)
        if published is not None:
            return published
        with controller.lock:
            current = controller.current
    return current


def run_ground_controller(controller):
    """Issue car controls from the latest path and the car's own state."""
    from run_escort_navigation import vec,yaw_of,ground_actuators,stop_car,save
    c=controller;cfg=c.cfg;car=None;planner=GroundPathFollower(cfg['tracking'])
    cooperative=not cfg.get('ground_only')
    last_formation_bytes=0
    try:
        car=RPC('127.0.0.1',41452,timeout=40)
        initial=car.call('simGetCollisionInfo','Husky1')['time_stamp']
        with (c.out/'controls.jsonl').open('x') as log:
            while not c.stop_event.is_set():
                tick=time.monotonic();before=dict(car.timing_ms)
                gp=car.call('simGetVehiclePose','Husky1');gs=car.call('getCarState','Husky1');collision=car.call('simGetCollisionInfo','Husky1')
                g=vec(gp['position'])+c.origins['Husky1'];yaw=yaw_of(gp['orientation']);stamp=gs['timestamp']/1e9;speed=float(gs['speed'])
                q=gp['orientation'];tilt=math.degrees(math.acos(np.clip(1-2*(q['x_val']**2+q['y_val']**2),-1,1)))
                support=None
                if collision['time_stamp']>initial:
                    initial=collision['time_stamp']
                    if collision['object_name'].startswith('Landscape') and collision['normal']['z_val']<-.8 and abs(collision['penetration_depth'])<.03:support=collision
                    else:c.error='new_collision:Husky1';c.stop_event.set();save(c.out/'collision.json',dict(Husky1=collision))
                if tilt>cfg.get('abort_ground_tilt_deg',float('inf') if cooperative else 30.):
                    c.error='ground_attitude_limit';c.stop_event.set()
                    save(c.out/'attitude_failure.json',dict(tilt_deg=tilt,pose=gp,state=gs,simulation_s=stamp))
                if c.goal_index<len(c.goals) and np.linalg.norm(g[:2]-c.goals[c.goal_index])<=cfg['goal_tolerance_m']:
                    c.goal_events.append(dict(goal=c.goal_index,position=g.tolist(),simulation_s=stamp,wall_ns=time.time_ns()));c.goal_index+=1
                if c.goal_index>=len(c.goals):c.stop_event.set()
                with c.lock:
                    current=c.current
                    if cooperative:c.ground_sample=(g,yaw,stamp)
                    if cfg['ground'].get('actuation_aware_path_score'):c.planning_odometry=(speed,stamp)
                if current and c.goal_index < len(c.goals):
                    current = controller_map_at(c, current, g, yaw, stamp, speed)
                elif current and stamp > getattr(current['grid'], 'previous_expires_at_s', np.inf):
                    current = None
                dt=1/cfg['controller_hz'];yaw_rate=0.
                if c.last_heading is not None:
                    old,old_s=c.last_heading;dt=max(.01,min(.5,stamp-old_s));yaw_rate=math.atan2(math.sin(yaw-old),math.cos(yaw-old))/dt
                c.last_heading=(yaw,stamp)
                v,w,gd=0.,0.,dict(reason='waiting_for_map')
                if current and not c.stop_event.is_set():
                    if stamp-current['stamp']<=cfg['map_age_limit_s']:
                        measured_yaw=yaw_rate if cfg.get('pose_yaw_prediction',False) else vec(gs['kinematics_estimated']['angular_velocity'])[2]
                        v,w,gd=planner.command(g,yaw,current['path'],current['grid'],measured_speed=speed,measured_yaw_rate=measured_yaw,
                                              map_age_s=max(0.,stamp-current['stamp']))
                        if tilt>cfg.get('slow_ground_tilt_deg',float('inf') if cooperative else 18.):
                            v=min(v,cfg.get('tilted_max_speed_m_s',.25));w*=.5
                            gd=dict(gd,attitude_limited=True,tilt_deg=tilt)
                    else:gd=dict(reason='stale_map')
                if c.escort:
                    limit, reason = c.escort.ground_limit(stamp,speed)
                    if limit < v or (limit==0 and abs(w)>0):
                        v = min(v,limit)
                        if limit==0:w=0.
                        gd = dict(gd,reason=reason,navigation_reason=gd['reason'])
                if c.stop_event.is_set():v,w=0.,0.;gd=dict(reason=c.error or ('goals_completed' if c.goal_index>=len(c.goals) else 'mission_stopped'))
                if cfg.get('flight_benchmark'):
                    v,w=0.,0.;gd=dict(reason='stationary_ground_flight_benchmark')
                stopped=(v<cfg.get('translation_stop_deadband_m_s',.001) and abs(w)<.05) or c.stop_event.is_set()
                c.speed_integral=0. if stopped or v<.04 else float(np.clip(c.speed_integral+.025*(v-speed)*dt,-.04,.04))
                if (0 if stopped else v)-speed<-.1:c.speed_integral=min(0.,c.speed_integral)
                steering,yaw_control=c.yaw_controller.command(w,yaw_rate,speed,dt,stopped)
                controls=ground_actuators(speed,v,steering,cfg,c.speed_integral,stopped)
                gd['yaw_control']=yaw_control
                command_wall_ns=time.time_ns()
                car.call('setCarControls',controls,'Husky1')
                if gd['reason']=='path_tracking' and v<.04 and abs(w)>=.05:gd=dict(gd,reason='turn_or_hold',decision_reason='path_tracking')
                row=dict(wall_ns=time.time_ns(),simulation_s=stamp,ground=g.tolist(),air=None,ground_tilt_deg=tilt,
                    ground_speed_m_s=speed,ground_yaw=yaw,ground_yaw_rate=yaw_rate,desired_v=v,desired_w=w,ground_gear=gs['gear'],
                    goal_index=c.goal_index,car_command=controls,ground_decision=gd,map_stamp=None if current is None else current['stamp'],
                    navigation_version=None if current is None else current['version'],support_contact=support,ground_only=not cooperative,
                    car_command_wall_ns=command_wall_ns,
                    collisions={'Husky1':collision},
                    rpc_ms={'car.'+k:v-before.get(k,0) for k,v in car.timing_ms.items()},control_wall_ms=(time.monotonic()-tick)*1000)
                receipt = getattr(current['grid'], 'aerial_receipt', None) if current else None
                if receipt and 'stamp_s' in receipt:
                    row['air_packet_age_at_use_s'] = stamp - receipt['stamp_s']
                    deadline = getattr(current['grid'], 'previous_expires_at_s', None)
                    if deadline is not None:
                        row['previous_packet_age_at_use_s'] = stamp - receipt['previous_stamp_s']
                        row['previous_packet_deadline_s'] = deadline
                if cooperative:
                    with c.lock:
                        air=c.air_sample
                        total_bytes=c.formation_bytes
                    row.update(formation_message_bytes=total_bytes-last_formation_bytes,
                               air_update_wall_ns=None, xy_error_m=None, signed_lag_m=None)
                    last_formation_bytes=total_bytes
                    if air is not None:
                        if air.get('frame')=='aircraft_odometry':
                            # Convert coordinates only for the synchronized evaluation record.
                            # Flight and per-robot perception have already completed their work.
                            origin=c.origins['Drone1']
                            air=dict(air,air=(origin+air['air']).tolist(),target=(origin+air['target']).tolist())
                        for key in ('air','air_velocity','air_command','air_decision','target','coordination','catchup'):
                            row[key]=air[key]
                        delta=g[:2]-np.asarray(air['air'][:2])
                        row.update(air_update_wall_ns=air['wall_ns'],air_simulation_s=air['simulation_s'],
                                   xy_error_m=float(np.linalg.norm(delta)),
                                   signed_lag_m=float(delta@[math.cos(yaw),math.sin(yaw)]))
                        row['collisions']['Drone1']=air['collision']
                c.records.append(row);log.write(json.dumps(row)+'\n');log.flush()
                c.stop_event.wait(max(0,1/cfg['controller_hz']-(time.monotonic()-tick)))
    except Exception as exc:c.error=repr(exc);c.stop_event.set()
    finally:
        c.stop_event.set()
        if car is not None:
            try:save(c.out/'shutdown_braking.json',stop_car(car,cfg))
            finally:car.close()


def profile_capture(client,template,out):
    """Actual native same-state RGB equivalence and limited capture benchmark."""
    from run_escort_navigation import save
    from escort_perception import decode_evaluation_arrays
    records=[];snapshots={}
    try:
        client.call('simPause',True)
        for mode in ['full','full_repeat','rgb_only','rgb_repeat','rgb_raw']:
            folder=out/'capture_profile'/mode;folder.mkdir(parents=True)
            req=dict(template,output=str(folder.resolve()),allow_live_capture=False,resolve_paused_vehicle_pose=True,navigation_rgb_only=mode.startswith('rgb'),navigation_raw_rgb=mode=='rgb_raw',verify_raw_rgb=mode=='rgb_raw')
            path=folder/'request.json';save(path,req)
            start=time.perf_counter();client.call('simRunConsoleCommand','LabelAudit.Capture '+str(path.resolve()))
            deadline=time.monotonic()+120
            while not (folder/'snapshot.json').exists():
                if time.monotonic()>deadline:raise TimeoutError(mode)
                time.sleep(.01)
            snap=json.loads((folder/'snapshot.json').read_text());assert snap['complete'];snapshots[mode]=snap
            records.append(dict(mode=mode,paused=True,wall_ms=(time.perf_counter()-start)*1000,manifest=snap))
        same=[]
        for name in ['Husky1','Drone1']:
            a=np.asarray(Image.open(out/'capture_profile/full'/(name+'_rgb.png'))).astype(int)
            b=np.asarray(Image.open(out/'capture_profile/rgb_only'/(name+'_rgb.png'))).astype(int)
            same.append(dict(name=name,max_abs=int(np.abs(a-b).max()),different_values=int((a!=b).sum()),values=int(a.size),
                camera_equal=all(a[k]==b[k] for a,b in zip(snapshots['full']['request']['cameras'],snapshots['rgb_only']['request']['cameras']) for k in ['position_cm','quaternion_xyzw','vehicle_position_cm','vehicle_quaternion_xyzw','width','height','fov'])))
        comparisons=[]
        for first,second in [('full','full_repeat'),('rgb_only','rgb_repeat'),('full_repeat','rgb_only')]:
            for name in ['Husky1','Drone1']:
                a=np.asarray(Image.open(out/'capture_profile'/first/(name+'_rgb.png'))).astype(int)
                b=np.asarray(Image.open(out/'capture_profile'/second/(name+'_rgb.png'))).astype(int)
                comparisons.append(dict(first=first,second=second,name=name,mean_abs=float(np.abs(a-b).mean()),different_values=int((a!=b).sum())))
        raw_equal=[]
        for camera in snapshots['rgb_raw']['request']['cameras']:
            name=camera['name'];folder=out/'capture_profile/rgb_raw'
            a=np.asarray(read_native_rgb(folder,name,camera));b=np.asarray(Image.open(folder/(name+'_rgb.png')).convert('RGB'))
            raw_equal.append(dict(name=name,exact=bool(np.array_equal(a,b)),max_abs=int(np.abs(a.astype(int)-b.astype(int)).max())))
        _,labels=decode_evaluation_arrays(out/'capture_profile/full')
    finally:client.call('simPause',False)
    for mode in ['full','rgb_pair','rgb_ground','rgb_ground_overview','raw_ground','raw_ground_overview']:
        for i in range(4):
            request=dict(template,navigation_rgb_only=mode!='full',navigation_raw_rgb=mode.startswith('raw'),require_vehicle_sources=mode=='full')
            request['cameras']=[dict(c) for c in template['cameras'] if mode in ['full','rgb_pair'] or c['name']=='Husky1']
            if mode in ['rgb_ground_overview','raw_ground_overview']:request['cameras'].append(dict(name='Overview',vehicle_name='Husky1',width=640,height=360,fov=90,mount_position_cm=[-700,-600,500],mount_pitch_yaw_roll=[-25,40,0]))
            start=time.perf_counter();snap=request_snapshot('127.0.0.1',request,out/'capture_profile'/f'{mode}_{i}')
            records.append(dict(mode=mode,paused=False,wall_ms=(time.perf_counter()-start)*1000,
                capture_ms=1000*snap['capture_wall_seconds'],snapshot_ms=1000*snap['snapshot_wall_seconds']))
            client.call('simRunConsoleCommand','obj gc')
    save(out/'capture_profile.json',dict(same_state_rgb=same,repeat_comparisons=comparisons,same_buffer_raw_png=raw_equal,full_labels=labels,records=records,
        world_times_equal=snapshots['full']['world_time_before']==snapshots['rgb_only']['world_time_before']))
