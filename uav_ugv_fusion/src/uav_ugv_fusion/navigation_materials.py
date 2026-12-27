"""Explicit manual navigation preferences; independent of collision truth."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np


# Shared float32 reduction contract for the full Python and compact native
# exports. The order is part of the ABI; these are navigation groups, not GT.
NAVIGATION_GROUP_NAMES=('terrain','rigid','task_avoid','unconditional_allow','wheel_conditional')
NAVIGATION_GROUP_NAMES_V3=NAVIGATION_GROUP_NAMES+('ground_surface',)
GROUND_SURFACE_CLASSES=(1,15,21)
TERRAIN_CLASSES=(1,3,8,9,10,11,15,21)


def navigation_group_classes(terrain_classes=None,include_ground_surface=False):
    terrain=tuple(sorted(set(TERRAIN_CLASSES if terrain_classes is None else terrain_classes)))
    if any(not isinstance(c,(int,np.integer)) or not 0<=c<24 for c in terrain):
        raise ValueError('Invalid terrain probability group classes')
    groups=(terrain,(4,5,7,13,14,20,22),(9,11),(3,6,8,23),(2,17,18))
    return groups+(GROUND_SURFACE_CLASSES,) if include_ground_surface else groups


def navigation_probability_groups(probability,terrain_classes=None,*,include_ground_surface=False):
    p=np.asarray(probability)
    if p.ndim!=2 or p.shape[1]!=24:raise ValueError('Expected 24-class probabilities')
    definitions=navigation_group_classes(terrain_classes,include_ground_surface)
    groups=np.zeros((len(p),len(definitions)),np.float32)
    for group,classes in enumerate(definitions):
        for c in classes:
            # Sequential class order and cast before addition match the ABI,
            # including the fixed .8 decision boundary.
            np.add(groups[:,group],p[:,c].astype(np.float32,copy=False),out=groups[:,group])
    return groups


def material_confirmation_enabled(cfg):
    return bool(cfg.get('material_confirmation',{}).get('enabled',False))


def ground_surface_review_enabled(cfg):
    return material_confirmation_enabled(cfg) and bool(cfg['material_confirmation'].get('ground_surface_review',False))


@lru_cache(maxsize=8)
def _manual_file(path):
    raw=Path(path).read_bytes();obj=json.loads(raw)
    if obj.get('schema')!='navigation_manual_decisions_v1':
        raise ValueError('Unsupported manual navigation policy schema')
    a=obj['answers']
    expected=['允许通行','满足条件时低速通行','允许通行','允许通行',
              '作为障碍避让','作为障碍避让','允许通行','作为障碍避让']
    if [a.get(f'material_{i}') for i in range(8)]!=expected:
        raise ValueError('Manual decisions changed; explicitly map the new decisions before use')
    if any('轮高' not in a.get(f'condition_{i}','') for i in (1,2)):
        raise ValueError('Grass/branch policy needs the recorded wheel-height condition')
    return dict(sha256=hashlib.sha256(raw).hexdigest(),answers=a,
                scope=a['scope'],collision_truth=False,
                unresolved=['suspended_thin_branch_has_no_separate_class'])


@lru_cache(maxsize=8)
def _wheel_source(path, expected_sha256, actor):
    raw=Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:
        raise ValueError('Wheel geometry source hash mismatch')
    obj=json.loads(raw);vehicles=obj['vehicle_sources']['vehicles']
    chosen=[v for v in vehicles if actor in str(v.get('actor',v.get('name','')))]
    # Source exporters have used both actor/name and a full actor_path.
    if not chosen:
        chosen=[v for v in vehicles if any(actor in str(v.get(k,'')) for k in ('path','actor_path','vehicle_name'))]
    if len(chosen)!=1:raise ValueError('Exactly one wheel telemetry actor required')
    wheels=chosen[0]['wheels']
    radii=[float(w['radius_cm'])/100 for w in wheels]
    if len(radii)!=4 or not np.isfinite(radii).all() or min(radii)<=0:
        raise ValueError('Four valid native wheel radii required')
    return dict(radius_m=min(radii),height_m=2*min(radii),
                radii_m=radii,source_file=path,source_sha256=expected_sha256,
                actor=actor,height_definition='wheel diameter from native radius_cm')


def manual_policy(cfg):
    path=cfg.get('manual_policy_file')
    if not path:return None
    policy=dict(_manual_file(str(Path(path).resolve())))
    wheel=cfg.get('wheel_geometry',{})
    if wheel.get('source_file') and wheel.get('source_sha256'):
        policy['wheel_geometry']=_wheel_source(str(Path(wheel['source_file']).resolve()),
                                              wheel['source_sha256'],wheel.get('actor','Husky1'))
    else:policy['wheel_geometry']=None
    return policy


def material_masks(label,hag,supported,cfg,probability_groups=None):
    """Class IDs follow render_label_rules.json's 24-column contract.

    Hanging leaf exemptions apply to UGV policy only. UAV retains raw geometry.
    Low grass is caution/slow; a thin fallen branch must be below wheel diameter.
    ID7 is deadwood; ID17 is fallen_branch, not a hanging-branch identity. Missing
    lower returns cannot justify a hanging-branch exemption in the body range.
    """
    policy=manual_policy(cfg)
    if policy is None:raise ValueError('Layered navigation requires manual_policy_file')
    label=np.asarray(label);hag=np.asarray(hag);supported=np.asarray(supported,bool)
    wheel=policy['wheel_geometry'];height=np.nan if wheel is None else wheel['height_m']
    contact=supported & (hag>=-.15) & (hag<cfg['car_height_m'])
    leaf=np.isin(label,[6,8,23]);gravel=label==3
    conditional=np.isin(label,[2,17,18])
    below=conditional & supported & (hag>=-.15) & (hag<height)
    slow=(below & np.isin(label,[2,18])) | (conditional & (~supported | (wheel is None)))
    allowed=leaf | gravel | below
    # Task avoidance and physical rigid identities are kept as separate masks.
    rigid=np.isin(label,[4,5,7,13,14,20,22])
    avoid=rigid | np.isin(label,[9,11])
    hard=contact & avoid
    hard |= contact & conditional & ~below
    # Unspecified materials retain the height/contact rule.
    hard |= contact & ~allowed & ~avoid & ~conditional & (hag>cfg['step_m'])
    if material_confirmation_enabled(cfg):
        setting=cfg['material_confirmation'];minimum=float(setting.get('probability_min',.8))
        groups=np.asarray(probability_groups)
        ground_review=ground_surface_review_enabled(cfg)
        if groups.shape not in [(len(label),len(NAVIGATION_GROUP_NAMES)),(len(label),len(NAVIGATION_GROUP_NAMES_V3))]:
            raise ValueError('Material confirmation requires full probabilities or navigation probability groups')
        if ground_review and groups.shape[1]!=len(NAVIGATION_GROUP_NAMES_V3):
            raise ValueError('Ground surface review requires the separate v3 group for classes 1/15/21')
        under_wheel=supported & (hag>=-.15) & (hag<height)
        allow_probability=groups[:,3]+groups[:,4]*under_wheel
        if ground_review:
            near_ground=supported & np.isfinite(hag) & (np.abs(hag)<=setting.get('ground_surface_max_abs_hag_m',.12))
            ground_probability=groups[:,5]*near_ground
            # This independent group must meet the threshold itself; excluded
            # mud/water/snow cannot lend it confidence. Preserve the old group.
            allow_probability=np.maximum(allow_probability,ground_probability)
        allowed=allow_probability>=minimum
        avoidance_probability=groups[:,1]+groups[:,2]
        material_hard=contact & (avoidance_probability>=minimum)
        material_hard |= contact & (hag>=height) & (groups[:,4]>=minimum)
        geometry_candidate=contact & ~allowed & ~material_hard
        geometry_candidate &= hag>float(setting.get('rigid_contact_height_m',.12))
        potential_contact=~supported | ((hag>=-.15)&(hag<cfg['car_height_m']))
        uncertain=potential_contact & (avoid|conditional|leaf|gravel|(label==0)) & ~allowed & ~material_hard
        uncertain |= geometry_candidate
        slow=(under_wheel & np.isin(label,[2,18]) & allowed) | uncertain
        result=dict(allowed=allowed,slow=slow,hard=material_hard|geometry_candidate,
                    material_hard=material_hard,geometry_candidate=geometry_candidate,uncertain=uncertain,
                    rigid=contact & (groups[:,1]>=minimum),task_avoid=contact & (groups[:,2]>=minimum),
                    conditional=conditional,wheel_height_missing=np.full(len(label),wheel is None)&conditional,
                    contact=contact)
        if ground_review:result.update(ground_surface_allowed=ground_probability>=minimum,allow_probability=allow_probability)
        return result
    return dict(allowed=allowed,slow=slow,hard=hard,rigid=contact & rigid,
                task_avoid=contact & np.isin(label,[9,11]),conditional=conditional,
                wheel_height_missing=np.full(len(label),wheel is None) & conditional,
                contact=contact)
