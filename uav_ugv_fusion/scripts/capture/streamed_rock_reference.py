#!/usr/bin/env python3
"""Preserve and replay the native streamed-rigid-rock lifecycle (no simulator in audit mode)."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from teleop.rpc import RPC
from uav_ugv_fusion.run_binding import sha256
from uav_ugv_fusion.small_rock_policy import SMALL_ROCK_MESHES, validate_streamed_policy, sensor_only_source


def save(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')


def command(host,folder,run_id,map_name,operation,label=None,small_rock_collision_policy='rigid'):
    if small_rock_collision_policy not in ('rigid','sensor_only'):raise ValueError('Unknown small-rock policy')
    folder=Path(folder).resolve();requests=folder/'requests';requests.mkdir(parents=True,exist_ok=True)
    stem=label or operation
    request=requests/(stem+'.json');response=requests/(stem+'_response.json')
    if request.exists() or response.exists():raise ValueError('Use a new native request identity')
    save(request,dict(schema='streamed-rock-request-v1',operation=operation,run_id=run_id,
        **({'small_rock_collision_policy':small_rock_collision_policy} if operation=='start' else {}),
        expected_map=map_name,folder=str(folder),response=str(response)))
    client=RPC(host,41451,timeout=180);before=time.monotonic_ns()
    try:client.call('simRunConsoleCommand','LabelAudit.StreamedRocks '+str(request))
    finally:client.close()
    deadline=time.monotonic()+180
    while not response.is_file():
        if time.monotonic()>deadline:raise TimeoutError('Streamed rock command did not produce a response')
        time.sleep(.05)
    result=json.loads(response.read_text());save(requests/(stem+'_timing.json'),dict(monotonic_bounds_ns=[before,time.monotonic_ns()]))
    if result.get('run_id')!=run_id or not result.get('healthy'):raise ValueError('Native rock tracking unhealthy; preserve evidence')
    return result


def seal(folder,run_id):
    folder=Path(folder)
    if (folder/'manifest.json').exists():raise ValueError('Journal is already sealed')
    save(folder/'manifest.json',dict(schema='streamed-rock-manifest-v1',run_id=run_id,
        files=[dict(path=str(p.relative_to(folder)),sha256=sha256(p),bytes=p.stat().st_size)
               for p in sorted(folder.rglob('*')) if p.is_file()]))


def inspect(folder,sessions=(),require_lifecycle=False):
    folder=Path(folder).resolve();manifest=json.loads((folder/'manifest.json').read_text())
    if manifest.get('schema')!='streamed-rock-manifest-v1':raise ValueError('Unexpected rock journal manifest')
    errors=[]
    def fail(message):errors.append(message)
    expected={row['path'] for row in manifest['files']}
    actual={str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file() and p!=folder/'manifest.json'}
    if actual!=expected:fail('Journal inventory differs')
    for row in manifest['files']:
        path=(folder/row['path']).resolve()
        if not path.is_relative_to(folder) or not path.is_file() or path.stat().st_size!=row['bytes'] or sha256(path)!=row['sha256']:
            fail('Journal byte mismatch: '+row['path'])
    events=[json.loads(line) for line in (folder/'events.jsonl').read_text().splitlines()]
    policy=events[0].get('small_rock_collision_policy','rigid') if events else 'rigid'
    if policy not in ('rigid','sensor_only'):fail('Unknown small-rock policy')
    small_meshes=SMALL_ROCK_MESHES
    if not events or events[0]['type']!='begin' or events[-1]['type']!='end' or events[-1].get('reason')!='requested_stop':fail('Journal has no clean start/end')
    active={};seen=set();upserts=[];removals=[];checkpoints={};observations=[];last_time=-1
    def read(name,dtype,count):
        path=(folder/name).resolve()
        if not path.is_relative_to(folder) or path.stat().st_size!=count*np.dtype(dtype).itemsize:raise ValueError('Invalid geometry byte length/path '+name)
        return np.fromfile(path,dtype=dtype)
    def states(event):
        try:validate_streamed_policy(event,policy)
        except ValueError as exc:fail(str(exc))
        items={s['id']:s for s in event['states']}
        if set(items)!=set(active):fail('Snapshot differs from active generations at '+str(event['sequence']))
        for key,state in items.items():
            n=active.get(key,{}).get('source_render_instances',-1)
            sensor_only=sensor_only_source(state,event,policy)
            if sensor_only and state.get('blocking_bodies')!=0:fail('Sensor-only source regained physical collision '+key)
            fields=('source_render_instances','proxy_instances','valid_bodies','sensor_only_bodies' if sensor_only else 'blocking_bodies')
            if not all(state.get(k)==n for k in fields):
                fail('Missing or nonblocking proxy bodies '+key)
            if not all(state.get(k) for k in ('source_registered','proxy_registered','proxy_hidden')):fail('Registration/visibility invalid '+key)
            for k in ('source_component','mesh','source_collision_enabled','source_visible','source_hidden_in_game'):
                if state.get(k)!=active.get(key,{}).get(k):fail('Source changed without new generation '+key+':'+k)
            probes=state.get('probes',[])
            if probes:
                direct=sum(any(r['body_query']['target_hit'] for r in p['rays']) for p in probes)
                world=sum(any(r['world_query']['target_hit'] for r in p['rays']) for p in probes)
                wheel=sum(any(r.get('wheel_query',{}).get('target_hit') for r in p['rays']) for p in probes)
                sensor=sum(any(r.get('sensor_query',{}).get('target_hit') for r in p['rays']) for p in probes)
                observations.append(dict(sequence=event['sequence'],id=key,probed=len(probes),direct_hits=direct,world_target_hits=world))
                observations[-1].update(sensor_only=sensor_only,wheel_target_hits=wheel,sensor_target_hits=sensor)
                if sensor_only and (world or wheel):fail('Sensor-only source blocks vehicle query '+key)
                if direct!=len(probes):fail('Native proxy body shape query missed '+key)
        return items
    for index,e in enumerate(events,1):
        if e.get('sequence')!=index or e.get('run_id')!=manifest['run_id']:fail('Sequence/run mismatch at '+str(index))
        if e['world_seconds']<last_time:fail('World clock moved backward')
        last_time=e['world_seconds'];int(e['airsim_timestamp_ns']);int(e['engine_frame'])
        if e['type']=='error':fail('Native error: '+str(e))
        if e['type']=='upsert':
            key=e['id'];n=e['source_render_instances']
            if key in seen or key in active:fail('Generation identity reused '+key)
            source=read(e['source_world_file'],'<f8',n*12).reshape(n,3,4)
            proxy=read(e['proxy_world_file'],'<f8',n*12).reshape(n,3,4)
            ids=read(e['render_index_file'],'<i4',n)
            if not np.isfinite(source).all() or not np.isfinite(proxy).all() or len(np.unique(ids))!=n or np.any(ids<0):fail('Invalid instance data '+key)
            difference=float(np.abs(source-proxy).max(initial=0))
            if difference>.01 or abs(difference-e['max_matrix_residual_cm'])>1e-9:fail('Matrix mismatch '+key)
            active[key]=e;seen.add(key);upserts.append(dict(id=key,mesh=e['mesh'],collision_rule=e.get('collision_rule','original_native_rock_simple_shapes'),instances=n,max_matrix_residual_cm=difference,sequence=index))
        elif e['type']=='remove':
            if e['id'] not in active:fail('Unknown removed generation '+e['id'])
            active.pop(e['id'],None);removals.append(dict(id=e['id'],sequence=index,phase=e['phase']))
            if e.get('registered_after_destroy') or e.get('bodies_after_destroy')!=0:fail('Ghost proxy not destroyed '+e['id'])
        elif e['type'] in ('observation','capture_checkpoint','end'):
            states(e)
            if not e.get('healthy'):fail('Native journal reported unhealthy')
            if e['type']=='capture_checkpoint':checkpoints[index]=e
    frames=[]
    for session in sessions:
        session=Path(session).resolve();meta=json.loads((session/'session.json').read_text())
        if meta.get('run_id')!=manifest['run_id']:fail('Session/journal run mismatch')
        if meta.get('streamed_rock_journal_path')!=str(folder):fail('Session journal binding mismatch')
        if meta.get('small_rock_collision_policy','rigid')!=policy:fail('Session small-rock policy differs from journal')
        for path in sorted((session/'render').glob('*/snapshot.json')):
            native=json.loads(path.read_text());state=native.get('streamed_rock_state',{});seq=state.get('sequence')
            try:validate_streamed_policy(state,policy)
            except ValueError as exc:fail(str(exc))
            checkpoint=checkpoints.get(seq)
            if not checkpoint or checkpoint.get('capture')!=str(path.parent) or state.get('run_id')!=manifest['run_id']:
                fail('Frame checkpoint missing/misbound: '+str(path));continue
            if state.get('states')!=checkpoint['states'] or not state.get('active') or not state.get('healthy'):
                fail('Frame state differs: '+str(path))
            if native['world_time_before']!=checkpoint['world_seconds'] or native['world_time_after']!=checkpoint['world_seconds']:
                fail('Frame/checkpoint world time differs')
            frames.append(dict(session=session.name,frame=path.parent.name,sequence=seq,world_seconds=checkpoint['world_seconds']))
    if not upserts:fail('No actual render-only rigid instances observed')
    if require_lifecycle and not removals:fail('No generation removal observed in lifecycle E2E')
    if require_lifecycle:
        removed={r['id'] for r in removals}
        woody={u['mesh'] for u in upserts if u['collision_rule'] in ('woody_lod0_material0_exact_triangles','fallen_branch_sensor_only')}
        for mesh in woody:
            old=[u for u in upserts if u['mesh']==mesh and u['id'] in removed]
            new=[u for u in upserts if u['mesh']==mesh and u['id'] not in removed]
            if not old or not new:fail('Woody mesh lifecycle has no removal and replacement: '+mesh)
    if not observations or not any(o['world_target_hits']>0 for o in observations):fail('No native world query hit a streamed proxy')
    if policy=='sensor_only' and not any(o['sensor_only'] and o['sensor_target_hits']>0 for o in observations):fail('No sensor query observed pass-through stones')
    return dict(schema='streamed-rock-audit-v1',run_id=manifest['run_id'],manifest_sha256=sha256(folder/'manifest.json'),
        errors=errors,passed=not errors,events=len(events),upserts=upserts,removals=removals,observations=observations,
        small_rock_collision_policy=policy,
        paired_frames_bound=len(frames),frames=frames,capture_checkpoints=len(checkpoints),
        max_sync_seconds=events[-1].get('max_sync_seconds'),sync_count=events[-1].get('sync_count'),
        full_p2_admitted=False,limits=['Exact two small-rock meshes and, when present, three identified woody LOD0 sections; no vehicle contact dynamics/clearance admission',
            'Mirrors synchronized before actor ticks and after LandscapeSubsystem update; physics insertion follows native engine order',
            'Original grass fade/WPO remain renderer behavior; source and collision generations are explicit',
            'World queries can be occluded by terrain/other stones; individual body queries are also preserved'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--folder',type=Path,required=True)
    p.add_argument('--session',type=Path,action='append',default=[]);p.add_argument('--require-lifecycle',action='store_true')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() or a.output.resolve().is_relative_to(a.folder.resolve()):p.error('Use new output outside sealed journal')
    result=inspect(a.folder,a.session,a.require_lifecycle);save(a.output,result);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)


if __name__=='__main__':main()
