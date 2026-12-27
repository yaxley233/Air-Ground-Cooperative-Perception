"""UE Python commandlet. New non-partitioned world, with no copied level actors."""
import os, json, unreal as u
from pathlib import Path
b=Path(os.environ['RIDGE'])
scene=b/'scene'
assert not (b/'freeze.json').exists()
def read(path):return json.loads(path.read_text())
assets=read(b/'evidence/asset_probe.json')
rows=read(scene/'objects.json')
level=u.get_editor_subsystem(u.LevelEditorSubsystem)
actors=u.get_editor_subsystem(u.EditorActorSubsystem)
worlds=u.get_editor_subsystem(u.UnrealEditorSubsystem)
shapes={}
meshes={}
for key in sorted({o['mesh'] for o in rows}):
    m=u.load_asset(assets[key]['path'])
    assert m
    meshes[key]=m
    shapes[key]=u.RidgeImport.shape_count(m)
(b/'evidence/mesh_shapes.json').write_text(json.dumps(shapes))
assert min(shapes.values())>0,shapes
name=read(scene/'terrain.json')['map']
assert not u.EditorAssetLibrary.does_asset_exist(name)
assert level.new_level(name)
w=worlds.get_editor_world()
mode=u.load_class(None,'/Script/AirSim.AirSimGameMode')
assert mode
w.get_world_settings().set_editor_property('default_game_mode',mode)
def spawn(cls,x=0.,y=0.,z=5.,yaw=0.,pitch=0.):
    a=actors.spawn_actor_from_class(cls,u.Vector((1200+x)*100,(-900+y)*100,z*100),u.Rotator(roll=0,pitch=pitch,yaw=yaw))
    assert a
    return a
p=spawn(u.PlayerStart)
sun=spawn(u.DirectionalLight,z=30,yaw=-145,pitch=-46)
sc=sun.get_component_by_class(u.DirectionalLightComponent)
sc.set_mobility(u.ComponentMobility.MOVABLE)
sc.set_intensity(12.)
sc.set_editor_property('atmosphere_sun_light',True)
# Weak diffuse fill for the RGB capture pass, which has near-black indirect light under the canopy.
# The key light keeps its shadows. No changes to geometry, depth, occlusion, or camera exposure.
for bearing in [20,200]:
    fill=spawn(u.DirectionalLight,z=25,yaw=bearing,pitch=-52).get_component_by_class(u.DirectionalLightComponent)
    fill.set_mobility(u.ComponentMobility.MOVABLE)
    fill.set_editor_property('atmosphere_sun_light',False)
    fill.set_cast_shadows(False)
    fill.set_intensity(.96)
    fill.set_light_color(u.LinearColor(.79,.88,1.,1.))
spawn(u.SkyAtmosphere)
sky=spawn(u.SkyLight,z=25).get_component_by_class(u.SkyLightComponent)
sky.set_mobility(u.ComponentMobility.MOVABLE)
sky.set_intensity(1.)
sky.set_editor_property('real_time_capture',False)
sky.set_editor_property('source_type',u.SkyLightSourceType.SLS_SPECIFIED_CUBEMAP)
sky.set_cubemap(u.load_asset('/Game/RuralAustralia/Sky/HDRI_02'))
sky.set_lower_hemisphere_color(u.LinearColor(.322917,.163359,.043728,1.))
fog=spawn(u.ExponentialHeightFog,z=0).get_component_by_class(u.ExponentialHeightFogComponent)
fog.set_editor_property('fog_density',.008)
land=u.RidgeImport.make_terrain(w,str(scene),u.load_asset('/Game/RuralAustralia/Landscape/MI_Landscape_Example_01'))
assert land
for o in rows:
    a=spawn(u.StaticMeshActor,o['x'],o['y'],o['z'],o['yaw'])
    a.set_actor_label(o['id']+'_'+o['mesh'])
    c=a.get_component_by_class(u.StaticMeshComponent)
    c.set_static_mesh(meshes[o['mesh']])
    c.set_collision_profile_name('BlockAll')
    c.set_mobility(u.ComponentMobility.STATIC)
    a.set_actor_scale3d(u.Vector(*([o['scale']]*3)))
    assert c.get_collision_enabled()==u.CollisionEnabled.QUERY_AND_PHYSICS
clutter=read(scene/'undergrowth.json')
for key,group in clutter.items():
    path=assets['SM_Scatter_02_B']['path'][:-1]+key[-1] if 'Scatter' in key else assets[key]['path']
    component=u.RidgeImport.add_batch(w,u.load_asset(path))
    for x,y,z,yaw,scale in group:
        t=u.Transform(location=u.Vector(100*(x+1200),100*(y-900),100*z),
                      rotation=u.Rotator(roll=0,pitch=0,yaw=yaw),scale=u.Vector(scale,scale,scale))
        component.add_instance(t,world_space=True)
    assert component.get_instance_count()==len(group)
road=read(scene/'north_road.json')
surface=u.load_asset('/Game/RuralAustralia/StaticMeshes/Props/Road_01/SM_Road_Spline_01')
assert surface
for start,finish in zip(road,road[1:]):
    tile=spawn(u.SplineMeshActor,*start)
    c=tile.get_component_by_class(u.SplineMeshComponent)
    c.set_mobility(u.ComponentMobility.MOVABLE)
    c.set_static_mesh(surface)
    v=u.Vector(*[(i-j)*100 for i,j in zip(finish,start)])
    c.set_start_and_end(u.Vector(0,0,0),v,v,v,True)
    c.set_collision_profile_name('BlockAll')
    c.set_mobility(u.ComponentMobility.STATIC)
assert level.save_current_level()
assert level.load_level(name)
w=worlds.get_editor_world()
objs=actors.get_all_level_actors()
index={a.get_actor_label().split('_SM_')[0]:a for a in objs if a.get_actor_label().startswith('RF_')}
assert len(index)==len(rows)
for o in rows:
    a=index[o['id']]
    c=a.get_component_by_class(u.StaticMeshComponent)
    assert c.get_collision_enabled()==u.CollisionEnabled.QUERY_AND_PHYSICS
    assert c.get_editor_property('static_mesh').get_name()==o['mesh']
    assert max(abs(v-t) for v,t in zip(a.get_actor_location().to_tuple(),[(1200+o['x'])*100,(-900+o['y'])*100,o['z']*100])) < .1
    assert abs(a.get_actor_scale3d().x-o['scale'])<1e-4
assert w.get_world_settings().get_editor_property('default_game_mode')==mode
result=dict(world=w.get_path_name(),player=[a.get_actor_location().to_tuple() for a in objs if isinstance(a,u.PlayerStart)],
    landscape=[a.get_actor_location().to_tuple() for a in objs if isinstance(a,u.Landscape)],static_rigid=len(index),shapes=shapes,
    mode=mode.get_path_name(),components=len(next(a for a in objs if isinstance(a,u.Landscape)).get_components_by_class(u.LandscapeComponent)))
result['vegetation']={a.get_actor_label():a.get_component_by_class(u.InstancedStaticMeshComponent).get_instance_count() for a in objs if a.get_actor_label() in clutter}
assert result['vegetation']=={k:len(v) for k,v in clutter.items()}
result['road_segments']=sum(isinstance(a,u.SplineMeshActor) for a in objs)
assert result['road_segments']==8
assert result['player']==[(120000.,-90000.,500.)] and result['components']==16
(b/'evidence/map_readback.json').write_text(json.dumps(result,indent=2))
