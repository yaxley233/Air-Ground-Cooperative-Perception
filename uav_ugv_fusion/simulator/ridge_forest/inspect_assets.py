import unreal as u,os,json
from pathlib import Path
b=Path(os.environ['RIDGE'])
p=b/'driving/work/engine/Content'
def get(obj,k):
    try:return str(obj.get_editor_property(k))
    except:return None
out={}
for f in sorted(p.rglob('*.uasset')):
    if f.stem.startswith(('SM_Tree_', 'SM_Rock_M','SM_GrassTree_', 'SM_Log_', 'SM_Rock_S','SM_Scatter_02_B','grass_medium_01_small')):
        name='/Game/'+str(f.relative_to(p).with_suffix(''))
        m=u.load_asset(name)
        if not m:continue
        bb=m.get_bounding_box()
        body=m.get_editor_property('body_setup')
        out[f.stem]=dict(path=name,lo=bb.min.to_tuple(),hi=bb.max.to_tuple(),simple=u.EditorStaticMeshLibrary.get_simple_collision_count(m),trace=get(body,'collision_trace_flag'))
level=u.get_editor_subsystem(u.LevelEditorSubsystem)
assert level.load_level('/Game/HerculesResearch/Maps/RuralAustralia_Hero')
world=u.get_editor_subsystem(u.UnrealEditorSubsystem).get_editor_world()
out['gamemode']=get(world.get_world_settings(),'default_game_mode')
for a in u.get_editor_subsystem(u.EditorActorSubsystem).get_all_level_actors():
    k=a.get_class().get_name()
    if k in ('Landscape','SkyLight','DirectionalLight','SkyAtmosphere','PlayerStart','ExponentialHeightFog','PostProcessVolume'):
        out[a.get_name()]=[k,str(a.get_actor_location()),str(a.get_actor_rotation()),get(a,'landscape_material'),[get(c,'intensity') for c in a.get_components_by_class(u.LightComponentBase)]]
(b/'evidence/asset_probe.json').write_text(json.dumps(out,indent=2))
