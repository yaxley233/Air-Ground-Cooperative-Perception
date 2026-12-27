#!/usr/bin/env python3
"""Capture and replay the bounded static-wood and dynamic vehicle source contract.

An audit of native sources, not a vehicle risk label or P1 release certificate.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation
from teleop.rpc import RPC
from uav_ugv_fusion.run_binding import sha256

MESHES = ['/Game/RuralAustralia/StaticMeshes/Vegetation/GrassTree_01/SM_GrassTree_'+x for x in ('03','04')]
MESHES += ['/Game/RuralAustralia/Scatter/SM_Scatter_02_'+x for x in 'ABCF']

def save(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')

def request(host,folder,run_id,map_name,operation):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    req=folder/(operation+'_request.json');out=folder/(operation+'.json')
    if req.exists() or out.exists():raise ValueError('Native source request already exists')
    save(req,dict(operation=operation,output=str(out),run_id=run_id,map=map_name,meshes=MESHES))
    c=RPC(host,41451,timeout=180);start=time.monotonic_ns()
    try:c.call('simRunConsoleCommand',('LabelAudit.InspectAssets ' if operation=='assets' else 'LabelAudit.RigidVegetation ')+str(req))
    finally:c.close()
    deadline=time.monotonic()+180
    while not out.exists():
        if time.monotonic()>deadline:raise TimeoutError('Native source response absent: '+str(out))
        time.sleep(.025)
    data=json.loads(out.read_text());save(folder/(operation+'_timing.json'),dict(monotonic_bounds_ns=[start,time.monotonic_ns()]))
    if operation=='assets':
        if not data.get('complete'):raise ValueError('Native asset source export incomplete')
    elif data.get('run_id')!=run_id or not data.get('checkpoint',{}).get('healthy'):
        raise ValueError('Rigid vegetation sources incomplete: '+str(out))
    return data

def capture(host,folder,run_id,map_name):
    request(host,folder,run_id,map_name,'assets')
    request(host,folder,run_id,map_name,'repair')
    time.sleep(.25)
    request(host,folder,run_id,map_name,'observe')
    return inspect_rigid(folder)

def inspect_rigid(folder):
    folder=Path(folder);assets=json.loads((folder/'assets.json').read_text())
    initial=json.loads((folder/'repair.json').read_text());settled=json.loads((folder/'observe.json').read_text())
    errors=[];rows=[]
    if initial['run_id']!=settled['run_id']:errors.append('Rigid source run IDs differ')
    meshes={m['mesh']:m for m in assets['meshes']}
    for g in initial['geometries']:
        ref=meshes[g['source_mesh']];v=np.asarray(g['vertices_cm']);f=np.asarray(g['triangles'],int)
        rv=np.asarray(ref['vertices_cm']);rf=np.concatenate([s['triangles'] for s in ref['sections'] if s['material_index']==0])
        if v[f].shape!=rv[rf].shape or not np.array_equal(v[f],rv[rf]):errors.append('Woody triangle buffer changed: '+g['source_mesh'])
    by_component={r['after']['source_component']:r for r in initial['repairs']}
    for row in settled['observations']:
        before=by_component[row['source_component']]['before'];matrix=np.asarray(by_component[row['source_component']]['world_matrices_3x4_cm'])
        if matrix.shape!=(row['instance_count'],12) or not np.isfinite(matrix).all():errors.append('Rigid instance matrices incomplete')
        if not row['healthy']:errors.append('Rigid component unhealthy: '+row['source_component'])
        def hits(r):
            return {kind:sum(q.get(kind,{}).get('target_hit',False) for p in r['probes'] for q in p['rays']) for kind in ('body_query','world_query','sensor_query','wheel_query')}
        count=sum(len(p['rays']) for p in row['probes']);h=hits(row)
        if not count or h['body_query']!=count:errors.append('Predetermined rigid body probes missed: '+row['source_mesh'])
        sensor_only=row.get('collision_rule')=='fallen_branch_sensor_only'
        if sensor_only:
            from uav_ugv_fusion.small_rock_policy import FALLEN_BRANCH_MESHES
            if row['source_mesh'] not in FALLEN_BRANCH_MESHES:errors.append('Unexpected pass-through mesh')
            if h['world_query'] or h['wheel_query']:errors.append('Fallen branch still blocks body/wheel queries')
            if not h['sensor_query']:errors.append('Fallen branch lost sensor occlusion')
        elif not h['world_query']:errors.append('No independent world target hit: '+row['source_mesh'])
        if [[q['start_cm'],q['end_cm']] for p in before['probes'] for q in p['rays']]!=[[q['start_cm'],q['end_cm']] for p in row['probes'] for q in p['rays']]:errors.append('Before/after probe selection differs')
        rows.append(dict(mesh=row['source_mesh'],instances=row['instance_count'],queries=count,before=hits(before),settled=h,collision_rule=row.get('collision_rule','woody_lod0_material0_exact_triangles'),
                         max_matrix_residual_cm=row['max_matrix_residual_cm']))
    if len(rows)!=3:errors.append('Expected all three exact woody meshes')
    return dict(schema='rigid-vegetation-source-audit-v1',run_id=initial['run_id'],passed=not errors,errors=errors,components=rows,
                source_hashes={name:sha256(folder/name) for name in ('assets.json','repair.json','observe.json')},
                limits=['Static placed woody sections only; same-state checkpoints reject later source changes',
                        'Body queries test preselected exact triangles; world occlusion remains explicit',
                        'Not a full vehicle contact, canopy clearance, P1 or risk-label certificate'])

def matrix(p):
    r=np.eye(4);r[:3,:3]=Rotation.from_quat(p['quaternion_xyzw']).as_matrix()*np.asarray(p['scale'])[None,:];r[:3,3]=p['position_cm'];return r

def inspect_vehicles(session,require_motion=False):
    session=Path(session);meta=json.loads((session/'session.json').read_text());errors=[];rows=[]
    angles=[[] for _ in range(4)];offsets=[[] for _ in range(4)];positions=[];revisions=[]
    def finite(x):
        if isinstance(x,dict):return all(finite(v) for v in x.values())
        if isinstance(x,list):return all(finite(v) for v in x)
        return not isinstance(x,float) or np.isfinite(x)
    for packet in sorted(session.glob('*.msgpack')):
        frame=packet.stem;p=session/'render'/frame/'snapshot.json';native=json.loads(p.read_text());state=native.get('vehicle_sources',{});rigid=native.get('rigid_vegetation',{})
        if state.get('schema')!='native-vehicle-sources-v1' or not state.get('complete') or not finite(state):errors.append(frame+': invalid native vehicle sources');continue
        if state['world_seconds']!=native['world_time_before'] or native['world_time_before']!=native['world_time_after']:errors.append(frame+': different world callback')
        if meta.get('scene_source_contract'):
            from uav_ugv_fusion.scene_source_audit import validate_scene_sources
            try:validate_scene_sources(state.get('scene_sources',{}),native['world_time_before'])
            except (ValueError,KeyError,TypeError) as exc:errors.append(frame+': '+str(exc))
        if not rigid.get('healthy') or rigid.get('run_id')!=meta.get('run_id') or rigid.get('world_seconds')!=state['world_seconds']:errors.append(frame+': invalid rigid checkpoint')
        if not set(rigid.get('required_streamed_sources',[]))<={s['source_component'] for s in native.get('streamed_rock_state',{}).get('states',[])}:errors.append(frame+': streamed woody source absent from journal')
        if int(state['airlib_ns_after'])<int(state['airlib_ns_before']):errors.append(frame+': native clock reversed')
        names={v['name']:v for v in state['vehicles']}
        if set(names)!={'Husky1','Drone1'}:errors.append(frame+': vehicle names differ');continue
        husky=names['Husky1'];cameras={c['name']:c for c in native['request']['cameras']}
        for name,v in names.items():
            cam=cameras[name]
            if np.linalg.norm(np.asarray(v['actor_world']['position_cm'])-cam['vehicle_position_cm'])>1e-5:errors.append(frame+': native actor/camera pose differs')
        positions.append(husky['actor_world']['position_cm']);bones={};body_count=0;roundtrip=0.
        for c in husky['components']:
            for b in c.get('bones',[]):
                bones[b['name']]=b;roundtrip=max(roundtrip,float(np.max(np.abs(matrix(c['component_world'])@matrix(b['component_space'])-matrix(b['world'])))))
            if 'bone_revision' in c:revisions.append(c['bone_revision'])
            for b in c.get('bodies',[]):
                body_count+=1
                if not b['valid'] or b['bone'] not in bones:errors.append(frame+': physical body has no preserved bone')
        if roundtrip>1e-5 or not body_count:errors.append(frame+': incomplete bone/body transforms')
        wheels=husky['wheels']
        if len(wheels)!=4 or {w['index'] for w in wheels}!={0,1,2,3}:errors.append(frame+': missing wheel identities')
        for w in wheels:
            if not w['valid'] or w['bone'] not in bones:errors.append(frame+': wheel source invalid')
            angles[w['index']].append(w['rotation_angle_deg']);offsets[w['index']].append(w['suspension_offset_cm'])
        rows.append(dict(frame=frame,world_seconds=state['world_seconds'],bones=len(bones),bodies=body_count,wheels=len(wheels),bone_roundtrip_max_cm=roundtrip,
                         snapshot_sha256=sha256(p),native_read_wall_ms=(state['engine_monotonic_after']-state['engine_monotonic_before'])*1000))
    displacement=float(np.max(np.linalg.norm(np.asarray(positions)-positions[0],axis=1))) if positions else 0.
    motion=dict(max_actor_displacement_cm=displacement,wheel_rotation_span_deg=[float(np.ptp(a)) if a else 0 for a in angles],
                suspension_span_cm=[float(np.ptp(a)) if a else 0 for a in offsets],bone_revisions=len(set(revisions)))
    if not rows:errors.append('No vehicle source frames')
    if require_motion and (displacement<10 or not all(x>5 for x in motion['wheel_rotation_span_deg'])):errors.append('Required actual vehicle/wheel motion not observed')
    return dict(schema='native-vehicle-source-audit-v1',run_id=meta.get('run_id'),session=str(session.resolve()),passed=not errors,errors=errors,
                frames=rows,observed_motion=motion,require_motion=require_motion,
                limits=['Game-thread exposed wheel/physics caches, not same physics substep as raster',
                        'Static PhysicsAsset is frozen separately; wheel contact is native raycast suspension, not four rigid wheel bodies',
                        'Bone roundtrip checks coordinate preservation, not suspension/contact mechanics accuracy',
                        'Per-recorded-frame sources only; no full-rate dynamics or trajectory safety certification'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True);p.add_argument('--session',type=Path)
    p.add_argument('--require-motion',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() or a.output.resolve().is_relative_to(a.folder.resolve()) or a.session and a.output.resolve().is_relative_to(a.session.resolve()):p.error('Use a new output outside raw source directories')
    report=dict(rigid=inspect_rigid(a.folder))
    if a.session:report['vehicle']=inspect_vehicles(a.session,a.require_motion)
    report['passed']=all(x['passed'] for x in report.values());save(a.output,report)
    print(json.dumps({k:v['errors'] for k,v in report.items() if isinstance(v,dict)},indent=2))
    if not report['passed']:raise SystemExit(2)

if __name__=='__main__':main()
