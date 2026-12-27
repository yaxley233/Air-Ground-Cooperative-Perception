#!/usr/bin/env python3
"""UE physical navigation with full-point maps, path tracking and a soft aerial escort.

Navigation never reads semantic/depth truth. A same-trajectory UGV-only shadow
map is scored after each decision. No vehicle pose replay is used for travel.
"""
import argparse
import os
import hashlib
import io
import json
import math
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import numpy as np
from PIL import Image, ImageDraw
from teleop.rpc import RPC
from teleop.live_labels import context, prepare, request_snapshot
from teleop.recording import capture_auxiliary, camera_capture_metadata, parse_lidar_acquisition
from controlled_scene import command
from streamed_rock_reference import command as rock_command
from vehicle_source_reference import capture as vehicle_sources
from resample_recorded_trajectories import measure_origins
from label_render_snapshot import decode_folder
from uav_ugv_fusion.engine_process import stop_engine
from escort_perception import Perception, score_labels, decode_evaluation_arrays
from escort_evaluation import EvaluationWorker
from run_escort_mapping import reference, brief
import run_resampled_full_pipeline as base
from uav_ugv_fusion.collection_contract import verify_semantic_baseline
from uav_ugv_fusion.recording import sha256_file
from uav_ugv_fusion.geometry import transform_points
from uav_ugv_fusion.lidar_projection import pose_matrix_ned
from uav_ugv_fusion.surface_batch import BatchSurfaceReceiver
from uav_ugv_fusion.surface_archive import TiledSurfaceArchive
from uav_ugv_fusion.understory_inputs import lower_surface
from uav_ugv_fusion.escort_navigation import GroundGrid, GroundPathFollower, GroundRoute, aerial_velocity
from uav_ugv_fusion.navigation_trace import NavigationTrace
from uav_ugv_fusion.active_scout import (Scout, TaskChannel, encode_observation, decode_observation,
                                       json_bytes, polyline_distance, FormationChannel, CatchUpMode, catchup_waypoint)

ROOT = Path(__file__).resolve().parents[2]
MAP = '/Game/HerculesResearch/Maps/RuralAustralia_Hero'
save, load = base.save, base.load


def vec(d):
    return np.array([d[k] for k in ['x_val','y_val','z_val']])


def yaw_of(q):
    x,y,z,w = [q[k] for k in ['x_val','y_val','z_val','w_val']]
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def native_world(lidar, origin, return_metadata=False):
    metadata = parse_lidar_acquisition(lidar)
    xyz = np.asarray(lidar['point_cloud']).reshape(metadata['columns_per_sweep'], metadata['channels'], 3)
    result = []
    for chunk in metadata['chunks']:
        points = xyz[chunk['columns']].reshape(-1,3)
        points = points[np.isfinite(points).all(1) & (np.linalg.norm(points,axis=1)>1e-8)]
        tb = pose_matrix_ned(chunk['body_pose_local_ned_gt']); tb[:3,3] += origin
        result.append(transform_points(points, tb@pose_matrix_ned(chunk['sensor_mount_pose'])))
    points=np.concatenate(result)
    return (points,metadata) if return_metadata else points


def stop_car(client,cfg=None):
    if cfg and cfg.get('ground_speed_control',{}).get('enabled'):
        from uav_ugv_fusion.ground_speed import stop_ground_vehicle
        return stop_ground_vehicle(client,cfg)
    if cfg and cfg.get('explicit_ground_brake',False):
        rows=[]
        for _ in range(60):
            state=client.call('getCarState','Husky1');speed=float(state['speed'])
            control=ground_actuators(speed,0.,0.,cfg,stopped=True)
            client.call('setCarControls',control,'Husky1')
            rows.append(dict(stamp=state['timestamp'],speed_m_s=speed,controls=control))
            if abs(speed)<.03:break
            time.sleep(.1)
        return rows
    client.call('setCarControls', dict(throttle=0., steering=0., brake=1., handbrake=True,
        is_manual_gear=True, manual_gear=1, gear_immediate=True), 'Husky1')


def ground_actuators(speed, target, steering, cfg, integral=0., stopped=False):
    """Explicit drive/brake interface; handbrake only after measured near-stop."""
    if cfg.get('ground_speed_control',{}).get('enabled'):
        from uav_ugv_fusion.ground_speed import ground_speed_controls
        return ground_speed_controls(speed,target,steering,cfg,integral,stopped)
    error=(0. if stopped else target)-speed
    gain=cfg.get('brake_speed_gain',.12) if error<0 else cfg.get('speed_gain',.08)
    effort=gain*error+integral
    if cfg.get('explicit_ground_brake',False):
        braking=abs(speed)>.03 and (stopped or effort<0)
        brake=float(np.clip(abs(effort),cfg.get('min_running_brake',.01),cfg.get('max_running_brake',.1))) if braking else 0.
        throttle=0. if braking or stopped else float(np.clip(effort,0.,cfg.get('max_throttle',.16)))
    else:
        throttle=float(np.clip(effort,cfg.get('min_throttle',-.008),cfg.get('max_throttle',.08)));brake=0.
    return dict(throttle=throttle,steering=float(steering),brake=brake,
        handbrake=bool(stopped and abs(speed)<.03),is_manual_gear=True,manual_gear=1,gear_immediate=True)


class AerialCommand(threading.Thread):
    """One in-flight synchronous RPC on its own connection; latest command wins."""
    def __init__(self, stop_event, duration, max_age):
        super().__init__(daemon=True)
        self.stop_event, self.duration, self.max_age = stop_event, duration, max_age
        self.lock = threading.Lock(); self.latest = None; self.error = None
        self.completed = 0; self.max_rpc_ms = 0.

    def publish(self, velocity, yaw):
        with self.lock: self.latest = (time.monotonic(), np.asarray(velocity).copy(), float(yaw))

    def run(self):
        client = None
        try:
            client = RPC('127.0.0.1', 41451, timeout=10)
            while not self.stop_event.is_set():
                with self.lock: command = self.latest
                if command is None:
                    self.stop_event.wait(.02); continue
                stamp, velocity, yaw = command
                if time.monotonic()-stamp > self.max_age: velocity = np.zeros(3)
                tick = time.monotonic()
                client.call('moveByVelocity', *map(float, velocity), self.duration, 0,
                            dict(is_rate=False, yaw_or_rate=math.degrees(yaw)), 'Drone1')
                self.max_rpc_ms = max(self.max_rpc_ms, (time.monotonic()-tick)*1000)
                self.completed += 1
        except Exception as exc:
            self.error = repr(exc); self.stop_event.set()
        finally:
            if client is not None:
                try: client.call('moveByVelocity', 0., 0., 0., .1, 0, dict(is_rate=True,yaw_or_rate=0.), 'Drone1')
                except Exception: pass
                client.close()


class Controller(threading.Thread):
    def __init__(self, cfg, origins, goals, out):
        super().__init__(daemon=True)
        self.cfg, self.origins, self.goals, self.out = cfg, origins, goals, out
        self.stop_event = threading.Event(); self.lock = threading.Lock()
        self.current = None; self.error = None; self.goal_index = 0
        self.scout_publication = None
        self.records = []; self.last_velocity = np.zeros(3)
        self.goal_events = []
        self.ground_sample = self.air_sample = None
        self.formation_bytes = 0
        self.last_heading = None
        self.air_altitude_reference = None
        self.flight_benchmark_origin = None
        self.flight_benchmark_settled_wall = None
        self.flight_benchmark_result = None
        self.local_survey = cfg.get('scout', {}).get('mode') == 'local_survey'
        self.cooperation_channel = None
        self.escort = None
        if self.local_survey and 'simulation_constraints' in cfg and not cfg.get('ground_only'):
            from uav_ugv_fusion.cooperation_constraints import CooperationChannel
            self.cooperation_channel = CooperationChannel(cfg['simulation_constraints'],out)
            if cfg.get('escort'):
                from uav_ugv_fusion.escort_guidance import EscortExchange
                self.escort = EscortExchange(cfg['escort'],self,self.cooperation_channel)
        if cfg.get('flight_benchmark'):
            offset=np.asarray(cfg['flight_benchmark']['offset_xy_m'],float)
            if cfg.get('ground_only') or offset.shape!=(2,) or not np.isfinite(offset).all() or not 1<np.linalg.norm(offset)<=40:
                raise ValueError('Flight benchmark requires a finite 1–40m offset and an aircraft')
        self.speed_integral=0.
        from uav_ugv_fusion.ground_speed import YawRateController
        self.yaw_controller=YawRateController(cfg)
        self.formation = FormationChannel(cfg['scout']) if not self.local_survey and cfg.get('scout',{}).get('coupled_formation',False) else None
        self.aerial_worker = None
        self.air_route_stamp=None;self.air_route_cursor=1
        self.version=0
        self.sensor_publications = 0
        self.catchup = CatchUpMode(cfg['scout']) if not self.local_survey and cfg.get('scout',{}).get('catchup_enabled',False) else None
        self.catchup_status = dict(active=False)
        self.forward_scout=None
        if not self.local_survey and cfg.get('scout',{}).get('forward_scout_enabled'):
            from uav_ugv_fusion.active_scout import ForwardScoutTarget
            self.forward_scout=ForwardScoutTarget(cfg['scout'],cfg['flight'])
        self.catchup_route = None
        self.catchup_route_stamp = -np.inf
        if cfg.get('online_navigation'):
            from uav_ugv_fusion.escort_online import AsyncTrace
            self.trace=AsyncTrace(out/'navigation_trace',goals,cfg['goal_tolerance_m']) if cfg.get('record_navigation_trace',False) else None
        else:
            self.trace=NavigationTrace(out/'navigation_trace',goals,cfg['goal_tolerance_m']) if cfg.get('record_navigation_trace',False) else None

    def publish(self, grid, path, ground_z, capture_stamp, goal_index, aerial_plan=None, expected=None):
        with self.lock:
            if expected is not None and self.current is not expected:
                return
            if aerial_plan is None and self.current is not None:
                aerial_plan = self.current.get('aerial_plan')
            self.version+=1
            if expected is None:
                self.sensor_publications += 1
            self.current = dict(grid=grid, path=path, ground_z=ground_z, stamp=capture_stamp, goal_index=goal_index,
                                aerial_plan=aerial_plan,version=self.version,published_wall_ns=time.time_ns(),
                                path_diagnostics=dict(getattr(grid,'path_diagnostics',{})))
            if self.scout_publication is not None:
                version, task = self.scout_publication
                if self._task_applies(self.current, version, task):
                    self.current['scout_task'] = task
            published=self.current
        if self.trace:self.trace.record(published)
        return published

    def _task_applies(self, current, source_version, task):
        scout = self.cfg['scout']
        age = current['stamp'] - task['stamp']
        return (task['goal_index'] == current['goal_index'] == self.goal_index
                and source_version <= current['version']
                and -scout.get('future_tolerance_s', .02) <= age <= scout.get('forward_path_ttl_s', 2.5))

    def update_scout_task(self, publication, task):
        with self.lock:
            current = self.current
            if not self.cfg['scout'].get('retain_task_on_publish', True):
                if current is publication:
                    current['scout_task'] = task
                return
            if current is None or task is None:
                return
            version = publication['version']
            if self.scout_publication is not None and version < self.scout_publication[0]:
                return
            if self._task_applies(current, version, task):
                self.scout_publication = (version, task)
                current['scout_task'] = task

    def run(self):
        from uav_ugv_fusion.escort_online import run_ground_controller
        flight = None
        try:
            if not self.cfg.get('ground_only'):
                flight = threading.Thread(target=self.run_flight, name='air_navigation', daemon=True)
                flight.start()
            run_ground_controller(self)
        except Exception as exc:
            self.error = repr(exc)
        finally:
            self.stop_event.set()
            if flight is not None:
                flight.join()

    def fly_local_survey(self, drone, initial_collision, log):
        from uav_ugv_fusion.local_survey import LocalSurvey
        from uav_ugv_fusion.escort_guidance import EscortFlight
        escort_flight = EscortFlight(self.cfg['flight'],self.escort, getattr(self,'launch_reference',None)) if self.escort else None
        launch_support = getattr(self,'launch_support',None)
        survey = None
        previous_stamp = None
        period = 1./self.cfg['controller_hz']
        flight = self.cfg['flight']
        while not self.stop_event.is_set():
            tick = time.monotonic()
            scan = drone.call('getLidarData','LidarSensor1','Drone1')
            state = drone.call('getMultirotorState', 'Drone1')
            kin = state['kinematics_estimated']
            u, vel = vec(kin['position']), vec(kin['linear_velocity'])
            stamp = state['timestamp']/1e9
            if survey is None and escort_flight is None:
                survey = LocalSurvey(flight, self.cfg['scout'].get('survey', {}), u, yaw_of(kin['orientation']))
            dt = period if previous_stamp is None else float(np.clip(stamp-previous_stamp,.02,.3))
            previous_stamp = stamp
            collision = drone.call('simGetCollisionInfo','Drone1')
            support_update = False
            if launch_support:
                from uav_ugv_fusion.escort_launch import on_launch_support
                baseline, initial_position = launch_support
                if np.linalg.norm(u-initial_position)>.23 or initial_position[2]-u[2]>.10:
                    launch_support=None
                elif collision['time_stamp']>initial_collision and on_launch_support(collision,baseline,u,initial_position):
                    initial_collision=collision['time_stamp']
                    support_update=True
            if collision['time_stamp'] > initial_collision:
                self.error = 'new_collision:Drone1'
                save(self.out/'collision.json', dict(Drone1=collision))
                self.stop_event.set()
                break
            points, meta = native_world(scan, np.zeros(3), True)
            age = (int(state['timestamp'])-max(int(c['stamp_end_ns']) for c in meta['chunks']))/1e9
            if escort_flight:
                v, target, yaw, detail = escort_flight.command(u,vel,points,stamp,age,dt,yaw_of(kin['orientation']))
                if support_update:
                    detail['launch_support_update']=True
            else:
                v, target, yaw, detail = survey.command(u, vel, points, stamp, age, dt)
            if self.stop_event.is_set():
                break
            if self.aerial_worker:
                self.aerial_worker.publish(v,yaw)
            else:
                drone.call('moveByVelocity', *map(float,v), flight['command_duration_s'], 0,
                           dict(is_rate=False, yaw_or_rate=math.degrees(yaw)), 'Drone1')
            row = dict(wall_ns=time.time_ns(), simulation_s=stamp, frame='aircraft_odometry',
                       air=u.tolist(), air_velocity=vel.tolist(), air_command=v.tolist(), target=target.tolist(),
                       air_decision=detail, catchup=None, coordination=None, formation_message_bytes=0,
                       collision=collision, control_wall_ms=1000*(time.monotonic()-tick))
            with self.lock:
                self.air_sample = row
            log.write(json.dumps(row)+'\n')
            log.flush()
            self.stop_event.wait(max(0,period-(time.monotonic()-tick)))

    def run_flight(self):
        drone = None
        previous_stamp = None
        try:
            drone = RPC('127.0.0.1', 41451, timeout=40)
            if self.cfg.get('async_aerial_command', False):
                self.aerial_worker = AerialCommand(self.stop_event, self.cfg['flight']['command_duration_s'],
                                                   self.cfg.get('command_max_age_s', .8))
                self.aerial_worker.start()
            initial = drone.call('simGetCollisionInfo', 'Drone1')['time_stamp']
            with (self.out/'air_controls.jsonl').open('x') as log:
                if self.local_survey:
                    self.fly_local_survey(drone, initial, log)
                    return
                while not self.stop_event.is_set():
                    tick = time.monotonic()
                    with self.lock:
                        ground = self.ground_sample
                        current = dict(self.current) if self.current is not None else None
                    if ground is None:
                        self.stop_event.wait(.01)
                        continue
                    g, yaw, ground_stamp = ground
                    rpc_before = dict(drone.timing_ms)
                    control_timing = {}
                    up = drone.call('simGetVehiclePose', 'Drone1')
                    us = drone.call('getMultirotorState', 'Drone1')
                    u = vec(up['position']) + self.origins['Drone1']
                    simulation_s = us['timestamp']/1e9
                    dt = .1 if previous_stamp is None else float(np.clip(simulation_s-previous_stamp, .02, .3))
                    previous_stamp = simulation_s
                    collision = drone.call('simGetCollisionInfo', 'Drone1')
                    if collision['time_stamp'] > initial:
                        self.error = 'new_collision:Drone1'
                        self.stop_event.set()
                        save(self.out/'collision.json', dict(Drone1=collision))
                    target = u.copy(); velocity=np.zeros(3); ad=dict(reason='waiting_for_map')
                    pose_message_bytes=0;air_yaw=yaw
                    coordination=None;formation_hold=False;feedforward=None
                    if self.formation:
                        _, pose_message_bytes = self.formation.update(g,u,ground_stamp,yaw)
                    intercept=None
                    if self.catchup and self.forward_scout is None:
                        intercept,status=self.catchup.update(self.formation.message,u,simulation_s)
                        with self.lock:
                            previous_status=self.catchup_status
                            self.catchup_status=status
                        if status['active']!=previous_status['active']:
                            self.air_route_stamp=None;self.catchup_route=None
                    if current and not self.stop_event.is_set():
                        target = np.r_[g[:2]+self.cfg['flight']['xy_offset_m'], current['ground_z']-self.cfg['flight']['agl_m']]
                        mode=self.cfg.get('scout',{}).get('mode','full')
                        if mode=='fixed_side':
                            target[:2]+=self.cfg['scout']['fixed_side_m']*np.array([-math.sin(yaw),math.cos(yaw)])
                        if mode in ['request','autonomous','decision']:
                            plan=current.get('aerial_plan')
                            if plan and simulation_s-plan['stamp']<=self.cfg['scout']['metadata_ttl_s']:
                                target=np.asarray(plan['target']);air_yaw=plan['yaw']
                                if plan.get('route'):
                                    route=np.asarray(plan['route'])
                                    route_id=plan.get('route_id',plan['stamp'])
                                    if self.air_route_stamp!=route_id:
                                        self.air_route_stamp=route_id;self.air_route_cursor=1
                                    while self.air_route_cursor<len(route)-1 and np.linalg.norm(u-route[self.air_route_cursor])<.6:
                                        self.air_route_cursor+=1
                                    target=route[min(self.air_route_cursor,len(route)-1)]
                            else:
                                if mode!='decision':target=u.copy()
                                else:target[:2]+=self.cfg['scout'].get('follow_lead_m',4.)*np.array([math.cos(yaw),math.sin(yaw)])
                                air_yaw=yaw_of(up['orientation'])
                        elif self.formation:
                            target[:2]=np.asarray(self.formation.message['ground'])[:2]
                            plan=current.get('aerial_plan') or {}
                            target[2]=np.asarray(plan.get('target',u))[2]
                            air_yaw=plan.get('yaw',yaw_of(up['orientation']))
                        elif 'scout' in self.cfg and self.formation is None:
                            # Legacy following needs live formation telemetry. Charge it.
                            pose_message_bytes=len(json_bytes(dict(stamp=simulation_s,position=g.tolist(),yaw=yaw,ground_z=current['ground_z'])))
                            pose_message_bytes+=len(json_bytes(dict(stamp=simulation_s,air_position=u.tolist())))
                        if self.formation and self.cfg['scout'].get('relative_tracking',False):
                            message=self.formation.message
                            air_yaw=message['yaw']
                            age=max(0.,simulation_s-message['stamp'])
                            feedforward=np.asarray(message['ground_velocity'])
                            anchor=np.asarray(message['ground'])[:2]+feedforward[:2]*age
                            offset=self.cfg['scout'].get('follow_lead_m',0.)*np.array([math.cos(air_yaw),math.sin(air_yaw)])
                            if mode in ['request','autonomous','decision']:
                                offset=np.asarray((current.get('aerial_plan') or {}).get('relative_offset_xy',[0.,0.]))
                            target[:2]=anchor+offset
                        if self.formation:
                            # Formation is an aircraft objective. It has no
                            # authority over the ground speed or path.
                            target,formation_hold,coordination=self.formation.constrain(g,u,target,simulation_s)
                            coordination['ground_control_affected']=False
                            if mode not in ['request','autonomous','decision']:
                                air_yaw=self.formation.message['yaw']
                                feedforward=np.asarray(self.formation.message['ground_velocity'])
                                age=max(0.,simulation_s-self.formation.message['stamp'])
                                target[:2]=np.asarray(self.formation.message['ground'])[:2]+feedforward[:2]*age
                                target[:2]+=self.cfg['scout'].get('follow_lead_m',0.)*np.array([math.cos(air_yaw),math.sin(air_yaw)])
                                if mode=='fixed_side':
                                    target[:2]+=self.cfg['scout']['fixed_side_m']*np.array([-math.sin(air_yaw),math.cos(air_yaw)])
                        control_timing['lidar_begin_wall_ns'] = time.time_ns()
                        lidar_tick=time.perf_counter()
                        lidar=drone.call('getLidarData','LidarSensor1','Drone1')
                        obstacles,lidar_metadata = native_world(lidar, self.origins['Drone1'],True)
                        control_timing['lidar_rpc_world_ms']=(time.perf_counter()-lidar_tick)*1000
                        if self.catchup and self.catchup_status['active'] and self.forward_scout is None:
                            coordination=dict(coordination or {},catchup=self.catchup_status)
                            air_yaw=self.formation.message['yaw']
                            feedforward=np.asarray(self.formation.message['ground_velocity'])
                            intercept[2]=target[2]
                            # Discard the sensing target even if a previous
                            # safe view route was retained by the planner.
                            if self.catchup_route is None or simulation_s-self.catchup_route_stamp>=1.:
                                waypoint,route_detail=catchup_waypoint(u,intercept,obstacles,self.cfg['flight']['radius_m'])
                                self.catchup_route=(waypoint,route_detail);self.catchup_route_stamp=simulation_s
                            target=self.catchup_route[0].copy()
                            coordination['intercept']=intercept.tolist()
                            coordination['catchup_route']=self.catchup_route[1]
                            if self.catchup_route[1]['route'] is None:feedforward=np.zeros(3)
                        if self.forward_scout is not None:
                            target,air_yaw,feedforward,forward_detail=self.forward_scout.command(
                                current.get('scout_task'),self.formation.message if self.formation else None,
                                u,obstacles,simulation_s,view=current.get('aerial_plan'))
                            with self.lock:self.catchup_status=forward_detail.get('catchup',dict(active=False,valid=True))
                            coordination=dict(coordination or {},forward_scout=forward_detail,ground_control_affected=False)
                        benchmark=self.cfg.get('flight_benchmark')
                        if benchmark:
                            if self.flight_benchmark_origin is None:self.flight_benchmark_origin=u.copy()
                            benchmark_goal=np.r_[self.flight_benchmark_origin[:2]+np.asarray(benchmark['offset_xy_m']),
                                current['ground_z']-self.cfg['flight']['agl_m']]
                            target=benchmark_goal.copy()
                            feedforward=np.zeros(3)
                            air_yaw=math.atan2(benchmark['offset_xy_m'][1],benchmark['offset_xy_m'][0])
                            distance=float(np.linalg.norm(u[:2]-benchmark_goal[:2]))
                            if benchmark.get('own_lidar_routing') and distance>.8:
                                target,benchmark_route=catchup_waypoint(u,benchmark_goal,obstacles,self.cfg['flight']['radius_m'])
                                coordination=dict(coordination or {},flight_benchmark_route=benchmark_route)
                            actual_speed=float(np.linalg.norm(vec(us['kinematics_estimated']['linear_velocity'])[:2]))
                            if distance<=.8 and actual_speed<.15:
                                if self.flight_benchmark_settled_wall is None:self.flight_benchmark_settled_wall=time.monotonic()
                                if time.monotonic()-self.flight_benchmark_settled_wall>=1.:
                                    self.flight_benchmark_result=dict(completed=True,final_xy_error_m=distance,
                                        final_xy_speed_m_s=actual_speed,origin=self.flight_benchmark_origin.tolist(),target=benchmark_goal.tolist())
                                    self.stop_event.set()
                            else:self.flight_benchmark_settled_wall=None
                        flight_cfg=self.cfg['flight']
                        if flight_cfg.get('free_3d') and self.formation and self.formation.message:
                            flight_cfg=dict(flight_cfg,cooperative_anchor=self.formation.message['ground'])
                        requested_height=float(target[2])
                        if flight_cfg.get('rate_limited_altitude_target',False) and not flight_cfg.get('free_3d'):
                            # A distant view height is a goal, not a tracking
                            # failure. Test tracking against the reachable
                            # altitude reference, which advances continuously.
                            if self.air_altitude_reference is None:self.air_altitude_reference=float(u[2])
                            step=flight_cfg['max_vertical_m_s']*dt
                            self.air_altitude_reference+=float(np.clip(requested_height-self.air_altitude_reference,-step,step))
                            target[2]=self.air_altitude_reference
                        if 'max_acceleration_m_s2' in flight_cfg:
                            flight_cfg=dict(flight_cfg,control_step_s=dt,velocity_step_m_s=flight_cfg['max_acceleration_m_s2']*dt)
                        control_timing['avoid_begin_wall_ns'] = time.time_ns()
                        avoid_tick=time.perf_counter()
                        velocity,ad = aerial_velocity(u,target,obstacles,flight_cfg,self.last_velocity,feedforward,
                            measured_velocity=vec(us['kinematics_estimated']['linear_velocity']))
                        scan_age=max(0.,(int(us['timestamp'])-max(int(x['stamp_end_ns']) for x in lidar_metadata['chunks']))/1e9)
                        ad['scan_age_s']=scan_age
                        if scan_age>flight_cfg.get('max_scan_age_s',float('inf')):
                            velocity=np.zeros(3);ad.update(reason='stale_lidar_brake',braking_safe=False)
                        if self.catchup and self.catchup_status['active'] and not self.catchup_status['valid']:
                            velocity=np.zeros(3);ad.update(reason='stale_catchup_message_brake',braking_safe=False)
                        ad['mission_mode']='catchup' if self.catchup and self.catchup_status['active'] else 'scout'
                        ad['requested_height_ned_m']=requested_height
                        ad['altitude_reference_ned_m']=float(target[2])
                        control_timing['avoidance_ms']=(time.perf_counter()-avoid_tick)*1000
                        control_timing['avoid_end_wall_ns'] = time.time_ns()
                        if not flight_cfg.get('free_3d') and 'abort_height_error_m' in flight_cfg and abs(u[2]-target[2])>flight_cfg['abort_height_error_m']:
                            self.error='altitude_tracking_bound';self.stop_event.set()
                            save(self.out/'altitude_failure.json',dict(air=u.tolist(),target=target.tolist(),simulation_s=simulation_s,
                                reason='Measured height deviated from own-LiDAR ground target; stop candidate, do not fly above canopy'))
                    if self.stop_event.is_set(): velocity=np.zeros(3)
                    if self.aerial_worker:
                        self.aerial_worker.publish(velocity,air_yaw)
                    else:
                        drone.call('moveByVelocity',*map(float,velocity),self.cfg['flight'].get('command_duration_s',.15),0,dict(is_rate=False,yaw_or_rate=math.degrees(air_yaw)),'Drone1')
                    self.last_velocity=velocity
                    row = dict(wall_ns=time.time_ns(), simulation_s=simulation_s, ground_stamp=ground_stamp,
                        ground=g.tolist(), air=u.tolist(), air_velocity=vec(us['kinematics_estimated']['linear_velocity']).tolist(),
                        target=target.tolist(), air_command=velocity.tolist(), air_decision=ad, catchup=dict(self.catchup_status),
                        coordination=coordination, formation_message_bytes=pose_message_bytes, collision=collision,
                        navigation_version=None if current is None else current['version'], timing=control_timing,
                        rpc_ms={k:v-rpc_before.get(k,0.) for k,v in drone.timing_ms.items()},
                        control_wall_ms=(time.monotonic()-tick)*1000)
                    with self.lock:
                        self.air_sample = row
                        self.formation_bytes += pose_message_bytes
                    log.write(json.dumps(row)+'\n')
                    log.flush()
                    self.stop_event.wait(max(0,1/self.cfg['controller_hz']-(time.monotonic()-tick)))
        except Exception as exc:
            self.error=repr(exc);self.stop_event.set()
        finally:
            self.stop_event.set()
            if self.cfg.get('flight_benchmark'):
                save(self.out/'flight_benchmark.json',self.flight_benchmark_result or dict(completed=False,
                    controller_error=self.error,origin=None if self.flight_benchmark_origin is None else self.flight_benchmark_origin.tolist()))
            if self.aerial_worker:
                self.aerial_worker.join(15)
                if self.aerial_worker.error: self.error='aerial_command:'+self.aerial_worker.error
                save(self.out/'aerial_command.json',dict(completed=self.aerial_worker.completed,error=self.aerial_worker.error,
                    max_rpc_ms=self.aerial_worker.max_rpc_ms,joined=not self.aerial_worker.is_alive(),max_inflight=1))
            if drone is not None:
                try:drone.call('moveByVelocity',0.,0.,0.,.15,0,dict(is_rate=True,yaw_or_rate=0.),'Drone1')
                finally:drone.close()



class Overview(threading.Thread):
    def __init__(self, controller, out):
        super().__init__(daemon=True); self.controller=controller; self.out=out; self.error=None
    def run(self):
        client=RPC('127.0.0.1',41452,timeout=40); self.out.mkdir()
        i=0
        try:
            while not self.controller.stop_event.is_set():
                start_ns=time.time_ns()
                names=['fpv','front_center'] if self.controller.cfg.get('record_ground_fov',False) else ['fpv']
                images=client.call('simGetImages',[dict(camera_name=n,image_type=0,pixels_as_float=False,compress=True) for n in names],'Husky1')
                end_ns=time.time_ns();image=images[0]
                if image['image_data_uint8']:
                    p=self.out/f'{i:06d}.png';p.write_bytes(bytes(image['image_data_uint8']))
                    camera_rows={}
                    for name,frame in zip(names,images):
                        if not frame['image_data_uint8']:raise RuntimeError('Empty video camera '+name)
                        if name=='front_center':(self.out/f'{i:06d}_fov.png').write_bytes(bytes(frame['image_data_uint8']))
                        camera_rows[name]={k:frame.get(k) for k in ['time_stamp','width','height','camera_position','camera_orientation']}
                    last=self.controller.records[-1] if self.controller.records else {}
                    with (self.out/'timestamps.jsonl').open('a') as log:
                        log.write(json.dumps(dict(frame=i,wall_ns=end_ns,request_start_wall_ns=start_ns,
                            simulation_s=last.get('simulation_s'),cameras=camera_rows,banner_pixels=0))+'\n')
                    i+=1
                self.controller.stop_event.wait(.5)
        except Exception as exc:self.error=repr(exc)
        finally:client.close()


def close_owned_engine(engine):
    if engine.poll() is None:
        stop_engine(engine.pid)
    engine.wait(timeout=10)


def vehicle_rpc(port, engine, ready_timeout_s=180):
    if engine is None:
        return RPC('127.0.0.1', port, timeout=120)
    deadline = time.monotonic() + ready_timeout_s
    while True:
        if engine.poll() is not None:
            raise RuntimeError(f'UE exited with {engine.returncode} while waiting for RPC {port}')
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f'UE vehicle RPC {port} did not become ready')
        client = None
        try:
            client = RPC('127.0.0.1', port, timeout=min(3., remaining))
            client.call('listVehicles')
        except OSError:
            if client is not None:
                client.close()
            time.sleep(min(.25, remaining))
            continue
        except BaseException:
            if client is not None:
                client.close()
            raise
        client.timeout = 120
        return client


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=ROOT/'configs/woodland.json')
    p.add_argument('--route', help='Short route name in the experiment configuration')
    p.add_argument('--mode', choices=('ground','cooperative'))
    p.add_argument('--profile', help='Vehicle speed profile in the experiment configuration')
    p.add_argument('--assistance', help='Aerial observation request policy in the experiment configuration')
    p.add_argument('--constraints-config', type=Path,
                   help='Replace the simulation_constraints block with the switches and values in this JSON file')
    p.add_argument('--escort-config', type=Path, help='Use the specified vehicle-relative aircraft guidance profile')
    p.add_argument('--terrain-projection', choices=('joint_points', 'independent_sweeps'),
                   help='Override the navigation terrain projection of the current semantic map')
    p.add_argument('--long-route-config', type=Path, help='Use the selected local subgoal and progress-recovery settings')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--launch',action='store_true',help='Launch and close this run\'s own UE process')
    p.add_argument('--prepare-only',action='store_true',help='Necessary capture/interface check without navigation')
    p.add_argument('--drive-check',action='store_true',help='Bounded actuator interface diagnosis')
    p.add_argument('--brake-check',action='store_true',help='Bounded actual speed/braking E2E before route validation')
    p.add_argument('--speed-diagnostic',action='store_true',help='Bounded wheel/body/time-base diagnosis, without navigation')
    p.add_argument('--goal-check',action='store_true',help='Validate and freeze goals before any navigation')
    p.add_argument('--capture-profile',action='store_true',help='Limited native RGB equivalence and capture timing')
    a=p.parse_args()
    from uav_ugv_fusion.navigation_profile import SCHEMA, resolve_profile
    source = load(a.config)
    out = a.output.resolve()
    selection = {k: getattr(a,k) for k in ('route','mode','profile','assistance')}
    engine_settings = None
    if source.get('schema') == SCHEMA:
        cfg, mc, engine_settings = resolve_profile(source, ROOT, out, **selection)
    else:
        if any(selection.values()):
            p.error('Route, mode, profile and assistance selectors require a short-route experiment configuration')
        cfg = source
        mc = load(cfg['map_config'])
    if a.constraints_config:
        cfg['simulation_constraints'] = load(a.constraints_config)
    if a.escort_config:
        cfg['escort'] = load(a.escort_config)
    if a.long_route_config:
        cfg['long_route'] = load(a.long_route_config)
    from uav_ugv_fusion.cooperation_constraints import validate_constraints
    validate_constraints(cfg)
    from uav_ugv_fusion.travel_time import configure as configure_travel_time
    configure_travel_time(cfg)
    from uav_ugv_fusion.mppi import configure
    configure(cfg)
    fusion = cfg.get('fusion') or {}
    compatible = (fusion.get('mode') == 'current' and not fusion.get('navigation_evidence')
                  and cfg['ground'].get('traversability_rule') == 'design_v4')
    virtual_position = cfg.get('simulation_constraints', {}).get('relative_position', {}).get('enabled', False)
    projection = a.terrain_projection or fusion.get('terrain_projection')
    if projection is None and compatible and virtual_position and not cfg.get('ground_only'):
        projection = 'independent_sweeps'
    if projection == 'independent_sweeps' and not compatible:
        p.error('Independent terrain requires the current semantic map and the design_v4 ground policy')
    if projection:
        if not fusion or projection not in ('joint_points', 'independent_sweeps'):
            p.error('Unsupported terrain projection for this navigation profile')
        fusion['terrain_projection'] = projection
    if cfg.get('scout',{}).get('mode') == 'local_survey' and (
            not cfg.get('online_navigation') or cfg['scout'].get('packet_selection') != 'local_observation'
            or cfg.get('value_feedback')):
        raise ValueError('Local survey requires online navigation and local observation selection')
    # Older profiles used a format-specific switch for automatic rendering.
    render_review = cfg.pop('auto_render_semantic_video', cfg.get('record_overview', True))
    if cfg.setdefault('auto_render_navigation_review', render_review):
        cfg.update(record_overview=True, record_ground_fov=True,
                   record_navigation_trace=True, record_semantic_fov=False)
    if a.launch:
        for port in [41451,41452]:
            try: connection=socket.create_connection(('127.0.0.1',port),timeout=1.)
            except OSError: continue
            connection.close()
            raise RuntimeError(f'Refusing to launch: an existing service is using vehicle port {port}')
    out.mkdir(parents=True,exist_ok=False)
    if engine_settings is not None:
        save(out/'engine_settings.json',engine_settings)
        save(out/'mapping.json',mc)
    with ExitStack() as resources:
        run_navigation_session(a, cfg, mc, out, resources)


def run_navigation_session(a, cfg, mc, out, resources):
    runid=uuid.uuid4().hex;engine=None;controller=None;overview=None;evaluator=None;started=time.monotonic()
    scene_map = cfg.get('scene_map', MAP)
    save(out/'config.json',cfg);save(out/'admission.json',verify_semantic_baseline(cfg['engine_settings'],root=Path(os.environ.get("FUSION_BASELINE_ROOT",ROOT)),**({'baseline_path':cfg['semantic_baseline']} if 'semantic_baseline' in cfg else {})))
    versions={str(a.config.resolve()):sha256_file(a.config),str(Path(cfg['map_config']).resolve()):sha256_file(cfg['map_config'])}
    registration_path = Path(cfg.get('registration_config',ROOT/'assets/spatial_pipeline/config.json'))
    libraries = [Path(cfg['ground'][k]) for k in ('planner_library','terrain_library') if cfg['ground'].get(k)]
    for source in (registration_path, ROOT/'src/uav_ugv_fusion/spatial_inputs.py',
                   ROOT/'src/uav_ugv_fusion/navigation_profile.py', Path(mc['semantic_config']), *libraries):
        versions[str(source.resolve())] = sha256_file(source)
    if cfg.get('aircraft_assistance'):
        source = ROOT/'src/uav_ugv_fusion/airborne_assistance.py'
        versions[str(source)] = sha256_file(source)
    if cfg.get('path_support_request'):
        source = ROOT/'src/uav_ugv_fusion/path_support_request.py'
        versions[str(source)] = sha256_file(source)
    if cfg.get('registration_runtime', {}).get('relative_position_yaw'):
        source = ROOT/'src/uav_ugv_fusion/partial_registration.py'
        versions[str(source)] = sha256_file(source)
    if cfg['ground'].get('_travel_time'):
        from uav_ugv_fusion.travel_time import NATIVE
        for source in (NATIVE, ROOT/'src/uav_ugv_fusion/travel_time.py',ROOT/'src/uav_ugv_fusion/travel_time_astar.cpp'):
            versions[str(source)] = sha256_file(source)
    if cfg.get('ground_planner') == 'mppi':
        source = ROOT/'src/uav_ugv_fusion/mppi.py'
        versions[str(source)] = sha256_file(source)
    if a.constraints_config:
        versions[str(a.constraints_config.resolve())] = sha256_file(a.constraints_config)
    if a.escort_config:
        versions[str(a.escort_config.resolve())] = sha256_file(a.escort_config)
    if a.long_route_config:
        versions[str(a.long_route_config.resolve())] = sha256_file(a.long_route_config)
    if (cfg.get('long_route') or {}).get('observation_memory'):
        source = ROOT/'src/uav_ugv_fusion/route_observation_memory.py'
        versions[str(source)] = sha256_file(source)
    if (cfg.get('long_route') or {}).get('enabled') or (cfg.get('fusion') or {}).get('terrain_projection'):
        for name in ('long_route.py', 'observation_terrain.py', 'evidence_fusion.py', 'navigation_value.py'):
            source = ROOT/'src/uav_ugv_fusion'/name
            versions[str(source)] = sha256_file(source)
    if cfg['ground'].get('subcell_obstacle_clearance'):
        source = ROOT/'src/uav_ugv_fusion/subcell_clearance.py'
        versions[str(source)] = sha256_file(source)
    if cfg['ground'].get('clearance_cost_per_m') or (cfg.get('fusion') or {}).get('navigation_layers_only'):
        source = ROOT/'src/uav_ugv_fusion/navigation_layers.py'
        versions[str(source)] = sha256_file(source)
    if cfg['ground'].get('continuous_ramp_ground'):
        source=ROOT/'src/uav_ugv_fusion/ramp_surface.py'
        versions[str(source)]=sha256_file(source)
    if (cfg.get('escort') or {}).get('obstacle_routing')=='all_returns_3d_v4':
        source=ROOT/'src/uav_ugv_fusion/escort_launch.py'
        versions[str(source)]=sha256_file(source)
    if cfg.get('escort'):
        guidance = ROOT/'src/uav_ugv_fusion/escort_guidance.py'
        versions[str(guidance)] = sha256_file(guidance)
        if cfg['escort'].get('obstacle_routing') in ('all_returns_3d_v2','all_returns_3d_v3','all_returns_3d_v4'):
            for name in ('escort_geometry.py','free_flight.py'):
                source = guidance.with_name(name)
                versions[str(source)] = sha256_file(source)
            if cfg['escort']['obstacle_routing'] in ('all_returns_3d_v3','all_returns_3d_v4'):
                source = guidance.with_name('escort_egress.py')
                versions[str(source)] = sha256_file(source)
    for f in [ROOT/'src/uav_ugv_fusion/surface_archive.py',ROOT/'src/uav_ugv_fusion/surface_batch.py',ROOT/'src/uav_ugv_fusion/surface_batch.cpp',Path(mc['surface_library']),Path(cfg['engine_settings']),Path(__file__),Path(__file__).with_name('escort_perception.py'),Path(__file__).with_name('escort_evaluation.py'),ROOT/'scripts/teleop/rpc.py',ROOT/'src/uav_ugv_fusion/escort_navigation.py',ROOT/'src/uav_ugv_fusion/active_scout.py',ROOT/'src/uav_ugv_fusion/flight_views.py',ROOT/'src/uav_ugv_fusion/navigation_batch.py',ROOT/'src/uav_ugv_fusion/models/region_matcher.py']:
        versions[str(f.resolve())]=sha256_file(f)
    for name in ['understory_inputs.py','navigation_trace.py','navigation_terrain.py','escort_online.py','cooperation_constraints.py','decision_scout.py','scout_value.py','local_survey.py','observation_health.py','ground_registration.py','metric_registration.py','registration_observation.py','roma_memory.py','roma_execution.py','observation_compression.py']:
        f=ROOT/'src/uav_ugv_fusion'/name;versions[str(f)]=sha256_file(f)
    if cfg.get('scout',{}).get('wire_codec') in ('quant8_zstd', 'quant8_zstd_columns'):
        from uav_ugv_fusion.observation_compression import LIBRARY
        if Path(LIBRARY).is_file():versions[str(Path(LIBRARY).resolve())]=sha256_file(LIBRARY)
    fused_path=cfg.get('registration_runtime',{}).get('fused_path')
    if cfg.get('registration_runtime',{}).get('backend')=='fused' and fused_path:
        for f in Path(fused_path).rglob('*'):
            if f.is_file() and f.suffix in ('.py','.so'):versions[str(f)]=sha256_file(f)
    native_runtime = cfg.get('native_scan_runtime')
    if native_runtime:
        native_project = (ROOT/native_runtime['project']).resolve()
        native_library = (ROOT/native_runtime['library']).resolve()
        versions[str(native_library)] = sha256_file(native_library)
        versions[str(native_project)] = sha256_file(native_project)
        if versions[str(native_library)] != native_runtime['sha256']:
            raise RuntimeError('Navigation LiDAR module differs from the selected build')
    save(out/'versions.json',versions)
    flexible_launch=(cfg.get('escort') or {}).get('obstacle_routing')=='all_returns_3d_v4'
    hover_stop=threading.Event();hover_thread=None;hover_state={'error':None,'rows':[]}
    tracked=False;frames=[];sums={mode:{s:np.zeros((24,24),np.int64) for s in ['all','geometric_blind','semantic_demand']}
                               for mode in ['UGV only','RoMa cooperative','GT same availability']}
    drone=car=None
    try:
        if a.launch:
            argv=[str(ROOT/'scripts/open_hercules_terrain.sh'),'--render-labels',scene_map,'-game','-ResX=1280','-ResY=720','-nosound','-unattended',
                  '-settings='+cfg['engine_settings'],'-abslog='+str(out/'engine_native.log')]
            if cfg.get('physics_substeps'):
                physics=cfg['physics_substeps']
                argv.append('-ini:Engine:[/Script/Engine.PhysicsSettings]:bSubstepping=True,MaxSubstepDeltaTime='+str(physics['step_s'])+
                            ',MaxSubsteps='+str(int(physics['max_steps']))+',MaxPhysicsDeltaTime='+str(physics['max_delta_s']))
            if native_runtime:
                # The shared lock and game flags are the same as the inspection launcher.
                # flock execs UE in place, retaining its PID for process and module audit.
                argv = ['flock','--nonblock','--no-fork',str(ROOT/'artifacts/hercules_game.lock'),
                        '/opt/UnrealEngine-5.2.1/Engine/Binaries/Linux/UnrealEditor',str(native_project),
                        *argv[2:],'-windowed','-NoSplash','-NoLoadingScreen']
            save(out/'engine_command.json',argv)
            with (out/'engine.log').open('w') as engine_log:
                engine=subprocess.Popen(argv,stdout=engine_log,stderr=subprocess.STDOUT)
                resources.callback(close_owned_engine, engine)
        drone=vehicle_rpc(41451, engine)
        resources.callback(drone.close)
        car=vehicle_rpc(41452, engine)
        resources.callback(car.close)
        if native_runtime:
            import psutil
            if engine is not None:
                native_pid = engine.pid
            else:
                pids = {item.pid for item in psutil.net_connections(kind='tcp')
                        if item.laddr and item.laddr.port == 41451 and item.status == psutil.CONN_LISTEN and item.pid}
                if len(pids) != 1:
                    raise RuntimeError('Cannot identify the attached navigation simulator process')
                native_pid = pids.pop()
            modules = {Path(m.path).resolve() for m in psutil.Process(native_pid).memory_maps()
                       if m.path.endswith('/libUnrealEditor-AirSim.so')}
            if modules != {native_library}:
                raise RuntimeError('The simulator loaded a different LiDAR module: '+str(modules))
            save(out/'native_scan_module.json',dict(pid=native_pid,module=str(native_library),
                 sha256=sha256_file(native_library),project_sha256=versions[str(native_project)]))
        loaded_settings = json.loads(drone.call('getSettingsString'))
        if loaded_settings != load(cfg['engine_settings']):
            raise RuntimeError('UE settings readback differs from the requested vehicle settings')
        if 'selection' in cfg:
            save(out/'engine_readback.json',loaded_settings)
        from scene_policy import require_natural_scene
        require_natural_scene(drone, out/'scene_policy_start.json')
        for n,cl in ([('Husky1',car)] if cfg.get('ground_only') else [('Husky1',car),('Drone1',drone)]):cl.call('enableApiControl',True,n)
        flight_gains=cfg.get('flight',{}).get('velocity_controller_gains')
        if flight_gains is not None and not cfg.get('ground_only'):
            for key in ('kp','ki','kd'):
                value=np.asarray(flight_gains[key],float)
                if value.shape!=(3,) or not np.isfinite(value).all() or np.any(value<0) or np.any(value>4):
                    raise ValueError('Invalid flight velocity controller '+key)
            returned=drone.call('setVelocityControllerGains',flight_gains['kp'],flight_gains['ki'],flight_gains['kd'],'Drone1')
            save(out/'flight_controller_profile.json',dict(gains=flight_gains,returned=returned,
                applied_before_arming=True,interface='setVelocityControllerGains',wall_ns=time.time_ns()))
        stop_car(car)
        if cfg.get('ground_only'):
            local=car.call('simGetVehiclePose','Husky1');world=car.call('simGetObjectPose','Husky1',False)
            origins_ue={'Husky1':[(world['position'][k]-local['position'][k])*v for k,v in zip(('x_val','y_val','z_val'),(100,100,-100))]}
        else:origins_ue=measure_origins(drone)
        origins={n:np.asarray(v)/100*[1,1,-1] for n,v in origins_ue.items()}
        save(out/'origins.json',origins_ue)
        rock_command('127.0.0.1',out/'scene/streamed',runid,scene_map,'start',
                     small_rock_collision_policy=cfg.get('small_rock_collision_policy','sensor_only'));tracked=True
        if cfg.get('husky_dynamics'):
            stable=0
            for _ in range(100):
                stable=stable+1 if abs(float(car.call('getCarState','Husky1')['speed']))<.02 else 0
                if stable>=5:break
                time.sleep(.1)
            response=command(drone,out/'dynamics','profile',runid,'husky_dynamics',**cfg['husky_dynamics'])
            if response.get('error') or 'dynamics_profile' not in response:raise RuntimeError(response.get('error','Missing dynamics profile result'))
            time.sleep(.5)
        # Vehicle physics recreation must precede welding the existing hull.
        # Recreating after the weld loses its collision exclusion state.
        command(drone,out/'scene','vehicle_repair',runid,'repair_vehicle')
        vehicle_sources('127.0.0.1',out/'scene/vegetation',runid,scene_map)
        template=context('127.0.0.1',ROOT/'configs/render_label_rules.json',scene_map)
        if cfg.get('ground_only'):
            template['cameras']=[c for c in template['cameras'] if c['name']=='Husky1']
            template['require_vehicle_sources']=False
            if 'Drone1' in drone.call('listVehicles'):raise RuntimeError('Ground-only run unexpectedly has a UAV actor')
        # Keep the air controller active during blocking model initialization.
        if not (a.goal_check or a.prepare_only or a.capture_profile or cfg.get('ground_only')):
            armed=drone.call('armDisarm',True,'Drone1')
            save(out/'arming.json',dict(accepted=armed))
            if not armed:raise RuntimeError('Aircraft arming was not accepted')
            if flexible_launch:
                from uav_ugv_fusion.escort_launch import launch_control
                hover_state['reference']='own_lidar_soft_altitude'
                def start_escort():
                    client=RPC('127.0.0.1',41451,timeout=20)
                    sender=None
                    try:
                        if cfg['flight'].get('remember_launch_floor'):
                            sender=AerialCommand(hover_stop,cfg['flight']['command_duration_s'],cfg['flight']['max_scan_age_s'])
                            sender.start()
                        launch_control(client,cfg['flight'],hover_stop,hover_state,sender)
                        if sender and sender.error:raise RuntimeError(sender.error)
                    except Exception as exc:
                        hover_state['error']=repr(exc)
                        hover_stop.set()
                    finally:
                        if sender:
                            hover_stop.set()
                            sender.join(12)
                            hover_state['command_rpc_completions']=sender.completed
                        client.close()
                hover_thread=threading.Thread(target=start_escort,name='escort_launch',daemon=True)
                hover_thread.start()
            else:
                if cfg.get('scout',{}).get('mode')=='local_survey':
                    from uav_ugv_fusion.local_survey import ground_below
                    kin=drone.call('getMultirotorState','Drone1')['kinematics_estimated']
                    launch=vec(kin['position'])
                    scan=drone.call('getLidarData','LidarSensor1','Drone1')
                    terrain=ground_below(native_world(scan,np.zeros(3)),launch[:2],launch[2])
                    # At rest the sensor can sit below its minimum measurable range.
                    base=launch[2] if terrain is None else terrain
                    startup_z=float(base-cfg['flight']['agl_m'])
                    hover_state.update(reference='own_launch' if terrain is None else 'own_downward_returns',
                                       initial_own_z_m=float(launch[2]))
                else:
                    ground_world=vec(car.call('simGetVehiclePose','Husky1')['position'])+origins['Husky1']
                    startup_z=float(ground_world[2]-cfg.get('startup_air_body_clearance_m',1.5)-origins['Drone1'][2])
                hover_state['target_local_ned_z_m']=startup_z
                def hold_startup():
                    client=RPC('127.0.0.1',41451,timeout=20)
                    try:
                        while not hover_stop.is_set():
                            returned=client.call('moveByVelocityZ',0.,0.,startup_z,.25,0,dict(is_rate=True,yaw_or_rate=0.),'Drone1')
                            pose=client.call('simGetVehiclePose','Drone1')
                            hover_state['rows'].append(dict(wall_ns=time.time_ns(),returned=returned,pose=pose))
                    except Exception as exc:hover_state['error']=repr(exc);hover_stop.set()
                    finally:client.close()
                hover_thread=threading.Thread(target=hold_startup,name='startup_hover',daemon=True);hover_thread.start()
                deadline=time.monotonic()+20;stable=0
                while time.monotonic()<deadline:
                    state=drone.call('getMultirotorState','Drone1');pose=drone.call('simGetVehiclePose','Drone1')
                    stable=stable+1 if abs(pose['position']['z_val']-startup_z)<.2 and np.linalg.norm(vec(state['kinematics_estimated']['linear_velocity']))<.3 else 0
                    if hover_state['error']:raise RuntimeError(hover_state['error'])
                    if stable>=3:break
                    time.sleep(.2)
                hover_state['ascent_verified']=stable>=3
                save(out/'startup_hover.json',hover_state)
                if not hover_state['ascent_verified']:raise RuntimeError('Fixed-altitude startup did not settle within 20 wall seconds')
        pure_navigation = (cfg.get('online_navigation') and not cfg.get('online_evaluation')
                           and not (cfg.get('goal_validation') or {}).get('rendered_surface_check')
                           and not any((a.prepare_only, a.drive_check, a.goal_check, a.capture_profile,
                                        a.brake_check, a.speed_diagnostic)))
        if pure_navigation:
            from uav_ugv_fusion.escort_online import navigation_snapshot
            request = dict(template, navigation_rgb_only=True, navigation_raw_rgb=True,
                           navigation_reuse_camera=cfg.get('reuse_sensor_capture', False),
                           require_vehicle_sources=False)
            with tempfile.TemporaryDirectory(dir=out) as work:
                folder = Path(work)/'rgb'
                snapshot = navigation_snapshot(drone, request, folder)
                cameras = {}
                for camera in template['cameras']:
                    name = camera['name']
                    size = (folder/(name+'_rgb.bgra8')).stat().st_size
                    if size != 4*camera['width']*camera['height']:
                        raise ValueError('Incomplete navigation warmup RGB for '+name)
                    cameras[name] = dict(width=camera['width'], height=camera['height'], bytes=size)
                save(out/'warmup.json', dict(mode='navigation_rgb', schema=snapshot['schema'],
                                            cameras=cameras, request_ms=snapshot['host_navigation_request_ms']))
        elif not (a.brake_check or a.speed_diagnostic):
            warm=prepare('127.0.0.1',template);save(out/'warmup.json',dict(path=str(warm)))
        print(json.dumps(dict(stage='capture_interface_ready')),flush=True)
        if a.capture_profile:
            from uav_ugv_fusion.escort_online import profile_capture
            profile_capture(drone,template,out)
            return
        if a.prepare_only:
            save(out/'result.json',dict(status='prepared_only',navigation_executed=False));return
        if a.speed_diagnostic:
            if cfg.get('ground_speed_control',{}).get('enabled'):
                from diagnose_ground_speed_research import diagnose
            else:
                from diagnose_ground_speed import diagnose
            warm=prepare('127.0.0.1',template);save(out/'warmup.json',dict(path=str(warm)))
            diagnose(car,drone,cfg,out,runid,template)
            return
        if a.brake_check:
            initial=vec(car.call('simGetVehiclePose','Husky1')['position'])
            hit=car.call('simGetCollisionInfo','Husky1')['time_stamp']
            check_start=time.monotonic();brake_start=None;rows=[];error=None
            maximum_tilt=0.;contact_rows=[]
            for step in range(160):
                elapsed=time.monotonic()-check_start
                gs=car.call('getCarState','Husky1');pose=car.call('simGetVehiclePose','Husky1')
                position=vec(pose['position']);speed=float(gs['speed'])
                collision=car.call('simGetCollisionInfo','Husky1')
                q=pose['orientation'];tilt=math.degrees(math.acos(np.clip(1-2*(q['x_val']**2+q['y_val']**2),-1,1)));maximum_tilt=max(maximum_tilt,tilt)
                if tilt>18:error='ground_attitude_limit'
                if collision['has_collided'] and collision['time_stamp']>hit:
                    hit=collision['time_stamp']
                    support=collision['object_name'].startswith('Landscape') and collision['normal']['z_val']<-.8 and abs(collision['penetration_depth'])<.03
                    if not support:error='new_collision'
                if brake_start is None and (elapsed>=4 or np.linalg.norm(position-initial)>=2.5):
                    brake_start=dict(elapsed=elapsed,position=position.tolist(),speed_m_s=speed)
                target=.8 if brake_start is None and not error else 0.
                controls=ground_actuators(speed,target,0.,cfg,stopped=target==0)
                car.call('setCarControls',controls,'Husky1')
                rows.append(dict(elapsed=elapsed,state=gs,pose=pose,tilt_deg=tilt,collision=collision,controls=controls,target_m_s=target))
                if step%3==0:
                    raw=command(drone,out/'contact_queries',str(step),runid,'vehicle_state')
                    state=raw.get('vehicle_sources',{});vehicle=next((v for v in state.get('vehicles',[]) if v['name']=='Husky1'),{})
                    contact_rows.append(dict(elapsed=elapsed,stamp=state.get('airlib_ns_after'),wheels=vehicle.get('wheels')))
                if error or (brake_start is not None and elapsed-brake_start['elapsed']>5):break
                time.sleep(.1)
            stop_car(car,cfg)
            stop_distance=None if brake_start is None else float(np.linalg.norm(position-np.asarray(brake_start['position'])))
            save(out/'brake_check.json',dict(rows=rows,brake_start=brake_start,final_speed_m_s=speed,
                 stopping_displacement_m=stop_distance,error=error,max_tilt_deg=maximum_tilt,contacts=contact_rows,
                 passed=brake_start is not None and brake_start['speed_m_s']>.3 and abs(speed)<.1 and stop_distance<=1 and error is None,
                 limitation='One actual low-speed straight brake on this terrain, not full dynamics identification'))
            return
        if a.drive_check:
            first=car.call('simGetVehiclePose','Husky1');initial=vec(first['position']);rows=[]
            initial_hit=car.call('simGetCollisionInfo','Husky1')['time_stamp']
            check_start=time.monotonic()
            for step in range(75):
                elapsed=time.monotonic()-check_start
                if elapsed>=15:break
                state=car.call('getCarState','Husky1');pose=car.call('simGetVehiclePose','Husky1')
                collision=car.call('simGetCollisionInfo','Husky1')
                throttle=.05;steering=0. if elapsed<5 else (.01 if elapsed<10 else -.01)
                if np.linalg.norm(vec(pose['position'])-initial)>4:break
                if collision['has_collided'] and collision['time_stamp']>initial_hit:
                    initial_hit=collision['time_stamp']
                    if not (collision['object_name'].startswith('Landscape') and collision['normal']['z_val']<-.8 and abs(collision['penetration_depth'])<.03):break
                controls=dict(throttle=throttle,steering=steering,brake=0.,handbrake=False,is_manual_gear=True,manual_gear=1,gear_immediate=True)
                car.call('setCarControls',controls,'Husky1')
                rows.append(dict(elapsed=elapsed,state=state,pose=pose,collision=collision,controls=controls))
                time.sleep(.2)
            stop_car(car,cfg);save(out/'drive_check.json',rows);return
        startpose=car.call('simGetVehiclePose','Husky1');g0=vec(startpose['position'])+origins['Husky1'];yaw=yaw_of(startpose['orientation'])
        rotation=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        goals=np.asarray(cfg['goal_offsets_body_xy_m'])@rotation.T+g0[:2]
        offsets_nominal=goals.copy()
        nominal=np.asarray(cfg.get('nominal_goals_world_xy_m',goals),float).copy()
        if 'goals_world_xyz_m' in cfg:nominal=np.asarray(cfg['goals_world_xyz_m'],float)[:,:2].copy()
        goal_details={};goal_xyz=None
        if a.goal_check and cfg.get('flyover_shadow_detail'):
            from route_flyover import record_shadow_detail
            result=record_shadow_detail(drone,np.asarray(cfg['goals_world_xyz_m'],float),out,template,cfg['flyover_shadow_detail'])
            save(out/'result.json',dict(status=result['status'],navigation_executed=False))
            return
        if a.goal_check and cfg.get('route_flyover'):
            from route_flyover import record
            result=record(drone,g0,np.asarray(cfg['goals_world_xyz_m'],float),cfg,out,template)
            save(out/'result.json',dict(status=result['status'],goals_overflown=len(result['events']),navigation_executed=False))
            return
        if a.goal_check and cfg.get('survey_terrain'):
            from survey_route_terrain import survey
            checked = survey(drone,g0,np.asarray(cfg['goals_world_xyz_m'],float),cfg,out,runid)
            save(out/'result.json',dict(status='static_survey_complete',map_sha256=checked['map_sha256'],navigation_executed=False))
            return
        if a.goal_check and cfg.get('goal_approach_audit'):
            from goal_approach_audit import audit
            checked = audit(drone,np.asarray(cfg['goals_world_xyz_m'],float),cfg,out,runid,template)
            save(out/'result.json',dict(status='goal_audit_complete',goals_checked=len(checked['results']),
                 all_centers_clear=checked['all_centers_clear'],navigation_executed=False))
            return
        if cfg.get('goal_validation'):
            from navigation_goals import select_goals
            goal_xyz,goal_details=select_goals(drone,nominal,g0[2],cfg,out/'goal_queries',runid,template)
            goals=goal_xyz[:,:2]
        save(out/'goals.json',dict(start_world_ned=g0.tolist(),goals_world_xy=goals.tolist(),
            goals_world_xyz=None if goal_xyz is None else goal_xyz.tolist(),nominal_world_xy=nominal.tolist(),
            body_offset_nominal_world_xy=offsets_nominal.tolist(),
            validation=goal_details,pose_teleport_used=False))
        if a.goal_check:
            save(out/'result.json',dict(status='goals_validated',navigation_executed=False));return
        regcfg=load(registration_path)['registration']
        perception=Perception(mc,regcfg,resident=cfg.get('resident_networks',False) and not cfg.get('verify_residency',True),cooperative=not cfg.get('ground_only',False),fast_inputs=cfg.get('online_navigation',False),registration_runtime=cfg.get('registration_runtime'),geometry_only=cfg.get('ground',{}).get('geometry_only',False))
        print(json.dumps(dict(stage='models_loaded')),flush=True)
        perception.configure_registration(cfg.get('registration_runtime',dict(mode='precise',backend='native')))
        active_files = perception.active_files()
        for path in active_files.values():
            if path not in versions:
                versions[path] = sha256_file(path)
        save(out/'versions.json', versions)
        active_mode = 'disabled' if cfg.get('ground_only') else perception.registration_runtime.get('mode', 'precise')
        save(out/'registration_runtime.json',dict(runtime=perception.registration_runtime, active_mode=active_mode,
             active_files={role: dict(path=path, sha256=versions[path]) for role,path in active_files.items()},
             roma_loaded=perception.roma is not None,
             input_contract=('ground only' if active_mode == 'disabled'
                             else 'semantic cloud, own gravity and virtual relative translation' if cfg.get('simulation_constraints',{}).get('relative_position',{}).get('enabled')
                             else 'local semantic cloud and own gravity; no RGB payload or relative pose'
                             if perception.registration_runtime.get('mode')=='semantic_cloud'
                             else 'RGB correspondence and native LiDAR depth')))
        registration_warmup = perception.warm_registration()
        if registration_warmup is not None:
            save(out/'registration_warmup.json', registration_warmup)
        if not cfg.get('ground_only'):
            air_state=drone.call('getMultirotorState','Drone1')
            air_pose=drone.call('simGetVehiclePose','Drone1')
            ground_pose=car.call('simGetVehiclePose','Husky1')
            if flexible_launch:
                # Only sensor readiness gates handoff. The escort controller
                # checks the age of every subsequent scan and guidance beacon.
                deadline=time.monotonic()+cfg['flight']['max_scan_age_s']+2.
                while not hover_state['error'] and time.monotonic()<deadline:
                    last=hover_state.get('last_valid_monotonic')
                    if last is not None and time.monotonic()-last <= cfg['flight']['max_scan_age_s']:
                        break
                    time.sleep(.025)
                last=hover_state.get('last_valid_monotonic')
                fresh=last is not None and time.monotonic()-last <= cfg['flight']['max_scan_age_s']
                ready=dict(passed=bool(fresh and not hover_state['error']),fresh_own_lidar=bool(fresh),
                           own_z_m=vec(air_pose['position'])[2],target_z_m=hover_state.get('target_local_ned_z_m'),
                           scope='Armed aircraft and recent checked LiDAR; nominal height is a flight objective')
            elif cfg.get('scout',{}).get('mode')=='local_survey':
                error=abs(vec(air_pose['position'])[2]-startup_z)
                ready=dict(own_altitude_error_m=float(error),passed=bool(error<.25),
                           scope='Aircraft local hover height after initialization')
            else:
                separation=(vec(ground_pose['position'])+origins['Husky1'])[2]-(vec(air_pose['position'])+origins['Drone1'])[2]
                ready=dict(air_height_above_body_m=float(separation),air_state=air_state,air_pose=air_pose,
                    ground_pose=ground_pose,passed=bool(separation>=.8),scope='Measured startup separation after all blocking initialization; not a route safety certificate')
            save(out/'startup_readiness.json',ready)
            if not ready['passed']:raise RuntimeError(hover_state['error'] or 'Aircraft startup readiness failed')
            hover_stop.set()
            if hover_thread:hover_thread.join(25)
            save(out/'startup_hover.json',hover_state)
            if hover_state['error'] or (hover_thread and hover_thread.is_alive()):raise RuntimeError('Startup hold did not finish cleanly')
            save(out/'preflight.json',dict(ground_state=car.call('getCarState','Husky1'),
                ground_pose=ground_pose,air_pose=air_pose,
                ground_collision=car.call('simGetCollisionInfo','Husky1'),air_collision=drone.call('simGetCollisionInfo','Drone1'),
                initialization='engine spawn settings only; no pose teleport during navigation'))
        if cfg.get('online_navigation'):
            from uav_ugv_fusion.escort_online import navigation_sensor_transport, run_online
            resources.enter_context(navigation_sensor_transport(cfg, car, out))
        controller=Controller(cfg,origins,goals,out)
        if flexible_launch:
            controller.launch_reference=np.array(hover_state['reference_ned'])
            if not hover_state.get('departed_spawn'):
                controller.launch_support=(hover_state['support_baseline'],np.array(hover_state['initial_position']))
        controller.start()
        if cfg.get('online_navigation'):
            run_online(cfg,mc,out,perception,origins_ue,template,car,controller,goals,frames)
            return
        if cfg.get('record_overview',True):
            overview=Overview(controller,out/'overview_frames');overview.start()
        deferred=cfg.get('deferred_evaluation',False)
        evaluator=EvaluationWorker(cfg,mc,out) if deferred else None
        if evaluator:evaluator.start()
        maps={name:BatchSurfaceReceiver(mc['surface_library'],mc['map_capacity']) for name in (['RoMa cooperative'] if deferred else sums)}
        archives={name:TiledSurfaceArchive(mc['surface_library'],out/'archive_cache'/name)
                  for name in ['UGV only','RoMa cooperative']} if cfg.get('persistent_archive',False) and not deferred else {}
        scout=Scout(cfg['scout'],cfg['flight']) if 'scout' in cfg else None
        channel=TaskChannel(cfg['scout']) if scout else None
        comm=[]
        if scout:
            (out/'evaluation_cache').mkdir()
            (out/'transport').mkdir()
        route=GroundRoute() if cfg.get('stable_ground_path',False) else None
        def make_path(grid,pose,goal):
            start = pose[:3, 3]
            if grid.mppi is not None or grid.travel_time_config:
                grid.planning_yaw = math.atan2(pose[1, 0], pose[0, 0])
            return route.plan(grid,start,goal,cfg['goal_tolerance_m']) if route else grid.path(start,goal,cfg['goal_tolerance_m'])
        def navigation_snapshot(receiver,stamp,center):
            bounds=GroundGrid.bounds(center,cfg['ground']) if cfg.get('local_navigation_snapshot',False) else None
            if cfg.get('navigation_projection',False):
                return receiver.navigation_snapshot(stamp,GroundGrid.bounds(center,cfg['ground']),cfg['ground']['class_cost'])
            return receiver.snapshot(stamp,xy_bounds=bounds)
        begin=time.monotonic()
        for i in range(cfg['max_frames']):
            if controller.stop_event.is_set() or time.monotonic()-begin>cfg['max_wall_s']:break
            tick=time.perf_counter();folder=out/'captures'/f'{i:06d}'
            sensor_start=time.perf_counter()
            sensor_args=[('Husky1',car,'front_center','getCarState'),('Drone1',drone,'bottom_center','getMultirotorState')]
            if cfg.get('parallel_auxiliary_capture',False):
                # Separate connections; each vehicle's RPC ordering is retained.
                with ThreadPoolExecutor(max_workers=2) as pool:
                    futures={n:pool.submit(capture_auxiliary,cl,n,cam,state) for n,cl,cam,state in sensor_args}
                    observations={n:f.result() for n,f in futures.items()}
            else:
                observations={n:capture_auxiliary(cl,n,cam,state) for n,cl,cam,state in sensor_args}
            auxiliary_ms=(time.perf_counter()-sensor_start)*1000
            snapshot_start=time.perf_counter()
            snapshot=request_snapshot('127.0.0.1',template,folder,timeout=180)
            snapshot_ms=(time.perf_counter()-snapshot_start)*1000
            for n in observations:observations[n]['camera_capture']=camera_capture_metadata(snapshot,n)
            capture_ms=(time.perf_counter()-tick)*1000
            gc_tick=time.perf_counter()
            # The complete snapshot manifest is published after GPU readbacks.
            # Reclaim destroyed capture actors before RoMa shares the GPU again.
            drone.call('simRunConsoleCommand','obj gc')
            gc_ms=(time.perf_counter()-gc_tick)*1000
            now=int(snapshot['request']['cameras'][0]['pose_airlib_ns'])/1e9
            early={}
            def publish_ground(g):
                start=time.perf_counter();t=start;measure={}
                for m in list(maps.values())+list(archives.values()):
                    m.ingest(g['world'],g['probability'],0,i,now)
                measure['ground_local_updates_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
                snap=navigation_snapshot(maps['RoMa cooperative'],now,g['body_pose'][:3,3])
                measure['local_snapshot_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
                grid=GroundGrid(snap,g['body_pose'][:3,3],cfg['ground'])
                measure['local_ground_grid_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
                index=min(controller.goal_index,len(goals)-1)
                path=make_path(grid,g['body_pose'],goals[index])
                measure['local_path_search_ms']=(time.perf_counter()-t)*1000;t=time.perf_counter()
                hag,support=lower_surface(g['world']-g['body_pose'][:3,3],workers=cfg['ground'].get('surface_workers',1))
                near=support&(np.linalg.norm(g['world'][:,:2]-g['body_pose'][:2,3],axis=1)<3)&(hag<.2)
                z=float(np.median(g['world'][near,2]+hag[near])) if near.any() else float(g['body_pose'][2,3]+.35)
                measure['local_height_ms']=(time.perf_counter()-t)*1000
                controller.publish(grid,path,z,now,index)
                measure['ugv_ready_to_local_path_ms']=(time.perf_counter()-start)*1000
                measure['local_path_published_ms']=(time.perf_counter()-tick)*1000
                early.update(grid=grid,path=path,z=z,index=index)
                return measure
            early_enabled=scout is not None and cfg.get('publish_ground_before_uav',False)
            outputs,reg,timing=perception.predict(observations,snapshot,origins_ue,folder,register=scout is None,
                                                  on_ground=publish_ground if early_enabled else None)
            if i==0 and cfg.get('resident_networks',False) and cfg.get('verify_residency',True):
                perception.resident=True
                resident_outputs,resident_reg,resident_timing=perception.predict(observations,snapshot,origins_ue,folder)
                differences={s:float(np.max(np.abs(outputs[s]['probability']-resident_outputs[s]['probability']))) for s in outputs}
                transform_difference=float(np.max(np.abs(np.asarray(reg.get('candidate_t_ugv_body_uav_body',np.eye(4)))-np.asarray(resident_reg.get('candidate_t_ugv_body_uav_body',np.eye(4))))))
                passed=all(v<=1e-6 for v in differences.values()) and transform_difference<=1e-4 and reg['accepted']==resident_reg['accepted']
                save(out/'gpu_residency_equivalence.json',dict(passed=passed,semantic_probability_max_difference=differences,transform_max_difference=transform_difference,offload_timing=timing,resident_timing=resident_timing,cold_first_frame=True))
                assert passed,'GPU residency changed prediction'
                outputs,reg,timing=resident_outputs,resident_reg,resident_timing
            timing['capture_gc_ms']=gc_ms
            timing['auxiliary_capture_ms']=auxiliary_ms
            timing['rgb_label_snapshot_ms']=snapshot_ms
            g,u=outputs['ugv'],outputs['uav']
            if cfg.get('record_semantic_fov',False):
                from semantic_video import record_semantic_frame
                record_semantic_frame(g,folder,out/'semantic_fov',i,now)
            ids=np.arange(len(u['body']));received=u;aerial_plan=None;scout_log=None
            if scout:
                tickscout=time.perf_counter()
                # Ground updates are local; only explicit task bytes cross to Scout.
                if not early:
                    for m in list(maps.values())+list(archives.values()):m.ingest(g['world'],g['probability'],0,i,now)
                    timing['ground_local_updates_ms']=(time.perf_counter()-tickscout)*1000
                ground_snapshot=maps['RoMa cooperative'].snapshot(now)
                preliminary=early['grid'] if early else GroundGrid(ground_snapshot,g['body_pose'][:3,3],cfg['ground'])
                goal_index=early['index'] if early else min(controller.goal_index,len(goals)-1)
                preliminary_path=early['path'] if early else make_path(preliminary,g['body_pose'],goals[goal_index])
                local_z=early.get('z')
                if not early and cfg.get('publish_local_before_cooperation',False):
                    hag_local,support_local=lower_surface(g['world']-g['body_pose'][:3,3])
                    near_local=support_local&(np.linalg.norm(g['world'][:,:2]-g['body_pose'][:2,3],axis=1)<3)&(hag_local<.2)
                    local_z=float(np.median(g['world'][near_local,2]+hag_local[near_local])) if near_local.any() else float(g['body_pose'][2,3]+.35)
                    controller.publish(preliminary,preliminary_path,local_z,now,goal_index)
                    timing['local_path_published_ms']=(time.perf_counter()-tick)*1000
                msg=channel.update(g['body_pose'][:3,3],math.atan2(g['body_pose'][1,0],g['body_pose'][0,0]),
                                   goals[goal_index],preliminary_path,now,goal_index,
                                   snapshot=ground_snapshot if cfg['scout']['mode']=='request' or cfg['scout'].get('receiver_feedback',False) else None)
                with controller.lock:catchup=dict(controller.catchup_status)
                if catchup.get('active'):
                    scout.last_target=None;scout.last_choice_s=-np.inf
                    target=u['body_pose'][:3,3].copy()
                    own_ground=scout._ground(u,target[None,:2])
                    if own_ground is not None and own_ground[1][0]<=1.5:
                        target[2]=own_ground[0][0]-cfg['flight']['agl_m']
                    scout_log=dict(reason='catchup_pauses_view_selection',yaw=msg['yaw'],selected=None,candidates=[])
                else:
                    target,scout_log=scout.plan(u,msg,now)
                timing['task_and_view_planning_ms']=(time.perf_counter()-tickscout)*1000-(0 if early else timing['ground_local_updates_ms'])
                aerial_plan=dict(target=target.tolist(),yaw=scout_log.get('yaw') if scout_log.get('yaw') is not None else msg['yaw'],stamp=msg['stamp'],route_id=i)
                if (scout_log.get('selected') or {}).get('route'):
                    aerial_plan['route']=scout_log['selected']['route']
                if cfg['scout'].get('relative_tracking',False):
                    offset=target[:2]-np.asarray(msg['position'])[:2]
                    radius=cfg['scout']['view_offset_max_m']
                    offset*=min(1.,radius/max(np.linalg.norm(offset),1e-9))
                    aerial_plan['relative_offset_xy']=offset.tolist()
                with controller.lock:catchup=dict(controller.catchup_status)
                if scout.local_gate is not None:
                    air_measurement = observations['Drone1']
                    air_stamp = int(air_measurement['camera_capture']['pose_airlib_ns']) / 1e9
                    ids,selection,signature = scout.select_local_packet(u, air_measurement['lidar_acquisition'], air_stamp)
                elif catchup.get('active'):
                    ids=np.empty(0,int);selection=dict(reason='catchup_pauses_blindspot_transfer',selected=0)
                else:
                    ids,selection=scout.select(u,msg,now)
                full_wire,_=encode_observation(u,np.arange(len(u['body'])),(folder/'Drone1_rgb.png').read_bytes(),now,i)
                transmission=dict(frame=i,stamp=now,full_shadow_bytes=len(full_wire),selection=selection,points=len(ids),sent=False,accepted=False,bytes=0)
                reg=dict(accepted=False,rejection_reasons=['no_transmission'])
                if len(ids):
                    wire,components=encode_observation(u,ids,(folder/'Drone1_rgb.png').read_bytes(),now,i,cfg['scout'].get('wire_codec','raw'))
                    if scout.allow_packet(len(wire),air_stamp if scout.local_gate is not None else now):
                        if scout.local_gate is not None:
                            scout.local_gate.last_sent = signature
                        received,rgb=decode_observation(wire)
                        assert received['sequence']==i and abs(received['stamp']-now)<1e-9
                        error=float(np.max(np.abs(received['body']-u['body'][ids])))
                        probability_error=float(np.max(np.abs(received['probability']-u['probability'][ids])))
                        assert error<1e-4 and probability_error<=.006
                        assert all(np.array_equal(received['reg'][k],v) for k,v in u['reg'].items())
                        transmission.update(sent=True,bytes=len(wire),components=components,
                                            sha256=hashlib.sha256(wire).hexdigest(),coordinate_error_m=error,probability_error=probability_error)
                        # RoMa uses the actual received image and native support.
                        with Image.open(io.BytesIO(rgb)) as im:
                            reg,rt=perception.register(g,received,g['decoded_rgb'],im.convert('RGB'))
                        timing.update(rt)
                        transmission['accepted']=reg['accepted']
                        ack=json_bytes(dict(sequence=i,accepted=reg['accepted'],stamp=now))
                        transmission['ack_bytes']=len(ack)
                        scout.acknowledge(u,ids,now,json.loads(ack)['accepted'])
                    else:
                        ids=np.empty(0,int);transmission.update(reason='budget_rejected',points=0)
                comm.append(transmission)
                aerial_plan['last_delivery_s']=float(scout.last_ack_s) if np.isfinite(scout.last_ack_s) else None
                save(out/'communication.json',dict(events=comm,task_events=channel.events,
                    application_bytes=sum(x['bytes']+x.get('ack_bytes',0) for x in comm)+channel.bytes))
                timing['scout_and_transport_ms']=(time.perf_counter()-tickscout)*1000
                del ground_snapshot
            estimated=g['body_pose']@np.asarray(reg['candidate_t_ugv_body_uav_body']) if reg['accepted'] else None
            placed=transform_points(received['body'],estimated) if reg['accepted'] else received['body']
            tickmap=time.perf_counter();events=[]
            for name,m in maps.items():
                for j,(source,item) in enumerate([('ugv',g),('uav',u)]):
                    if scout and j==0:
                        events.append(dict(map=name,source=source,action='local_already_consumed',points=len(g['world'])))
                        continue
                    registered=j==0 or (name!='UGV only' and reg['accepted'])
                    xyz=placed if j==1 and name=='RoMa cooperative' else item['world']
                    pp=item['probability']
                    if scout and j==1:
                        xyz=placed if name=='RoMa cooperative' and reg['accepted'] else u['world'][ids]
                        pp=received['probability'] if reg['accepted'] else u['probability'][ids]
                    event=m.ingest(xyz,pp,j,i,now,registered=registered)
                    events.append(dict(map=name,source=source,**event))
            if archives and reg['accepted']:
                archives['RoMa cooperative'].ingest(placed,received['probability'],1,i,now)
            archive_storage={n:m.storage(now) for n,m in archives.items()}
            timing['map_updates_ms']=(time.perf_counter()-tickmap)*1000
            tickmap=time.perf_counter()
            index=min(controller.goal_index,len(goals)-1)
            if scout and not reg['accepted']:
                grid=preliminary
                path=preliminary_path if index==goal_index else make_path(grid,g['body_pose'],goals[index])
            else:
                snap=navigation_snapshot(maps['RoMa cooperative'],now,g['body_pose'][:3,3])
                grid=GroundGrid(snap,g['body_pose'][:3,3],cfg['ground'])
                path=make_path(grid,g['body_pose'],goals[index])
            np.savez(out/'navigation_grid_latest.npz',cost=grid.cost,origin=grid.origin,cell=grid.cell,start=g['body_pose'][:3,3],goal=goals[index],path=path)
            if not len(path):
                np.savez(out/'blocked_grid_latest.npz',cost=grid.cost,origin=grid.origin,cell=grid.cell,start=g['body_pose'][:3,3],goal=goals[index])
            if scout and cfg.get('publish_local_before_cooperation',False):
                ground_z=local_z
            else:
                hag,known=lower_surface(g['world']-g['body_pose'][:3,3])
                near=known&(np.linalg.norm(g['world'][:,:2]-g['body_pose'][:2,3],axis=1)<3)&(hag<.2)
                ground_z=float(np.median(g['world'][near,2]+hag[near])) if near.any() else float(g['body_pose'][2,3]+.35)
            controller.publish(grid,path,ground_z,now,index,aerial_plan)
            timing['map_to_path_ms']=(time.perf_counter()-tickmap)*1000
            # World debug lines use the simulation's global-NED origin (Husky spawn).
            if len(path)>1:
                pp=np.c_[path,np.full(len(path),ground_z-.15)]-origins['Husky1']
                drone.call('simPlotLineStrip',[dict(x_val=float(x),y_val=float(y),z_val=float(z)) for x,y,z in pp],[0.,1.,1.,1.],5.,3.,False)
            # A decision has been published before any supervision is opened.
            if evaluator:
                timing['evaluation_queue_wait_ms']=evaluator.submit((i,now,outputs,received,ids,placed,dict(reg),folder,observations))
            else:
                evaluation_start=time.perf_counter()
                if cfg.get('memory_evaluation_decode',False):
                    labeldir,label_report=decode_evaluation_arrays(folder)
                    label_exit=0 if label_report['accepted'] else 2
                    save(out/'labels'/f'{i:06d}'/'report.json',label_report)
                else:
                    labeldir=out/'labels'/f'{i:06d}';label_exit=decode_folder(folder,labeldir)
                timing['gt_decode_ms']=(time.perf_counter()-evaluation_start)*1000
                truth=score_labels(outputs,labeldir);geometry={s:dict(world=outputs[s]['world']) for s in outputs}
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
            record=dict(frame=i,archive_storage=archive_storage,time=now,world_s=snapshot['world_time_before'],
                capture_wall_s=snapshot.get('capture_wall_seconds'),capture_ms=capture_ms,timing=timing,registration=reg,
                points={s:len(outputs[s]['world']) for s in outputs},events=events,path_points=len(path),
                goal_index=index,path_diagnostics=grid.path_diagnostics,ground_z=ground_z,labels_gate_exit=None if deferred else label_exit,scores={} if deferred else scores,transitions={} if deferred else transition,
                scout=scout_log,aerial_plan=aerial_plan,
                native_input_hashes={} if deferred else {n:dict(
                    xyz_float32_sha256=hashlib.sha256(np.asarray(v['lidar']['point_cloud'],np.float32).tobytes()).hexdigest(),
                    acquisition_sha256=hashlib.sha256(json.dumps(v['lidar_acquisition'],sort_keys=True).encode()).hexdigest(),
                    columns=v['lidar_acquisition']['observed_columns'],rays=len(v['lidar']['point_cloud'])//3)
                    for n,v in observations.items()},
                input_hashes={} if deferred else {str(p.relative_to(out)):sha256_file(p) for p in folder.iterdir() if p.is_file()},
                wall_ms=(time.perf_counter()-tick)*1000)
            frames.append(record);save(out/'frames.json',frames)
            print(json.dumps(dict(stage='navigation',frame=i,goal=controller.goal_index,path_points=len(path),accepted=reg['accepted'],
                wall_ms=record['wall_ms'],xy=controller.records[-1]['xy_error_m'] if controller.records else None)),flush=True)
            controller.stop_event.wait(max(0,cfg['semantic_every_s']-(time.perf_counter()-tick)))
        controller.stop_event.set();controller.join(50)
        if overview: overview.join(45)
        if evaluator:
            drain=time.perf_counter();evaluator.finish()
            for frame in frames:
                evaluated=evaluator.results[frame['frame']]
                frame['timing'].update(evaluated.pop('evaluation_timing'))
                frame.update(evaluated)
            sums=evaluator.sums
            save(out/'frames.json',frames)
            save(out/'evaluation_worker.json',dict(submitted=len(frames),completed=len(evaluator.results),
                 queue_capacity=2,drain_ms=(time.perf_counter()-drain)*1000,error=evaluator.error,
                 labels_read_by_navigation=False))
        for m in archives.values():m.flush()
        records=controller.records
        positions={k:[r[k] for r in records if r.get(k) is not None] for k in ('ground','air')}
        travel={k:float(np.linalg.norm(np.diff(samples,axis=0),axis=1).sum()) if len(samples)>1 else 0 for k,samples in positions.items()}
        xy_errors=[r for r in records if r.get('xy_error_m') is not None]
        result=dict(status='completed' if controller.goal_index==len(goals) and not controller.error else 'bounded_run_ended',
            controller_error=controller.error,overview_error=overview.error if overview else None,goals_reached=controller.goal_index,goals_total=len(goals),
            frames=len(frames),control_updates=len(records),goal_events=controller.goal_events,travel_m=travel,
            moving_xy_error_m={q:float(np.quantile([r['xy_error_m'] for r in xy_errors if abs(r['ground_speed_m_s'])>.2],v)) for q,v in [('p50',.5),('p95',.95),('max',1)]} if any(abs(r['ground_speed_m_s'])>.2 for r in xy_errors) else {},
            xy_error_m={q:float(np.quantile([r['xy_error_m'] for r in xy_errors],v)) for q,v in [('p50',.5),('p95',.95),('max',1)]} if xy_errors else {},
            scores={name:{s:base.summary(m) for s,m in subs.items()} for name,subs in sums.items()},
            transitions={k:sum(f['transitions'][k] for f in frames) for k in frames[0]['transitions']} if frames else {},
            pose_replay_for_travel=False,semantics_labels_used_for_navigation=False,wall_seconds=time.monotonic()-begin,
            limitations=['same-trajectory UGV-only shadow is not a separate closed-loop UGV-only route',
                         'simulation odometry and shared escort positions', 'sparse camera/native evaluation reference',
                         'softmax entropy is not calibrated risk', 'render/GT capture overhead included in wall cadence'])
        save(out/'result.json',result)
        if scout:
            communications=load(out/'communication.json')
            communications['formation_bytes']=sum(r.get('formation_message_bytes',0) for r in records)
            communications['mission_stop_bytes']=len(json_bytes(dict(command='mission_stop',goal_index=controller.goal_index)))
            communications['application_bytes']+=communications['formation_bytes']+communications['mission_stop_bytes']
            communications['transport']='in-process serialized messages; no radio/link throughput claim'
            if controller.formation: communications['formation_events']=controller.formation.events
            save(out/'communication.json',communications)
    except Exception as exc:
        events = list(controller.goal_events) if controller is not None else []
        published_frames = controller.sensor_publications if controller is not None and cfg.get('online_navigation') else len(frames)
        save(out/'failure.json',dict(error=repr(exc),frames=published_frames,completed_frame_records=len(frames),wall_s=time.monotonic()-started,
            goal_events=events,goals_reached=len(events),control_updates=len(controller.records) if controller is not None else 0))
        raise
    finally:
        hover_stop.set()
        if hover_thread:
            hover_thread.join(25)
            save(out/'startup_hover.json',hover_state)
        if controller:controller.stop_event.set();controller.join(45)
        if overview:overview.join(45)
        if evaluator and evaluator.is_alive():
            try:evaluator.finish()
            except Exception as exc:save(out/'evaluation_failure.json',dict(error=repr(exc)))
        if car is not None:
            try:stop_car(car,cfg)
            except Exception:pass
            if not cfg.get('ground_only'):
                try:drone.call('moveByVelocity',0.,0.,0.,.15,0,dict(is_rate=True,yaw_or_rate=0.),'Drone1')
                except Exception:pass
            if tracked:
                try:rock_command('127.0.0.1',out/'scene/streamed',runid,scene_map,'stop')
                except Exception:pass
            try:
                from scene_policy import require_natural_scene
                require_natural_scene(drone, out/'scene_policy_finish.json')
            except Exception as exc:
                save(out/'scene_policy_failure.json',dict(error=repr(exc)))
        resources.close()
        if cfg['auto_render_navigation_review'] and (out/'overview_frames/timestamps.jsonl').is_file():
            subprocess.run([sys.executable, str(ROOT/'scripts/make_navigation_review.py'),
                            str(out), '--allow-incomplete'], check=True)



if __name__=='__main__':main()
