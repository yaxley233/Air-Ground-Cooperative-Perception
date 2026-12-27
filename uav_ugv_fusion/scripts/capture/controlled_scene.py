"""Controlled live-scene client. Requests and raw replies are immutable artifacts."""
import json
import time
from pathlib import Path


def command(client, folder, name, run_id, operation, **fields):
    folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
    request=folder/(name+'.request.json');response=folder/(name+'.response.json')
    if request.exists() or response.exists():raise ValueError('Refuse to overwrite a scene observation')
    request.write_text(json.dumps(dict(schema='fusion-controlled-scene-request-v1',run_id=run_id,
        operation=operation,**fields),indent=2)+'\n')
    before=time.monotonic_ns()
    client.call('simRunConsoleCommand',f'LabelAudit.ControlledScene {request.resolve()} {response.resolve()}')
    deadline=time.monotonic()+60
    while not response.exists():
        if time.monotonic()>deadline:raise TimeoutError('Controlled scene reply missing: '+name)
        time.sleep(.05)
    result=json.loads(response.read_text())
    if result.get('run_id')!=run_id:raise ValueError('Controlled scene run identity differs')
    (folder/(name+'.host.json')).write_text(json.dumps(dict(monotonic_bounds_ns=[before,time.monotonic_ns()]))+'\n')
    return result


def layout(index):
    """Fixed before development: dev=0, two independently rearranged layouts=1/2."""
    center=[6000.,-2000.,10000.]
    def box(name,xyz,size,pitch=0,yaw=0):
        return dict(id=name,center_cm=[center[i]+xyz[i] for i in range(3)],size_cm=size,
                    pitch_yaw_roll_deg=[pitch,yaw,0])
    # Geometry and lateral arrangements differ; none is a renamed recording.
    configurations=[
        [(850,-330,65),(950,0,90),(750,230,125),(1300,420,150)],
        [(1100,270,65),(800,-260,100),(1000,20,140),(1550,-100,150)],
        [(950,-150,70),(1150,330,100),(800,-360,150),(1450,100,175)]]
    plane,slope,post,wall=configurations[index]
    boxes=[box('floor',(-200,0,-25),(4400,4000,50)),
           box('plane',plane,(220+index*20,200,130+index*10)),
           box('slope',slope,(300,180,20),pitch=12+index*3,yaw=index*7),
           box('narrow_post',post,(20+index*4,20+index*4,250+index*25)),
           box('occlusion_boundary',wall,(30,420+index*25,300+index*25))]
    return dict(schema='fusion-controlled-layout-v1',layout_id=['development','acceptance_a','acceptance_b'][index],
        role='development' if index==0 else 'held_out_acceptance',anchor_cm=center,boxes=boxes,
        roi=dict(center_xy_m=[center[0]/100+7,center[1]/100],half_width_m=12.,cell_m=.2,
                 position_uncertainty_m=.10),
        motion_schedule=[dict(motion='stationary',seconds=6),dict(motion='translation',seconds=8),
                         dict(motion='rotation',seconds=8)],
        control_profile=dict(drone_translation_m_s=.35,drone_rotation_deg_s=4.,
                             car_translation_throttle=.18,car_rotation_throttle=.15,car_rotation_steering=.4),
        scope='transient Engine BasicShapes Cube simple collision, static rigid dry support; no rural terrain certification')
