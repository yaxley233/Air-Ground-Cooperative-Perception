"""Validation pair from Figure 2, from cached features to an A* path."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from drive import configuration, selection, LIBRARY, ROOT
from escort_perception import Perception
from prepare_spatial_inputs_v2 import load_pair
from run_fullpoint_semantics import frame_args, load_semantic_checkpoint
from uav_ugv_fusion.cloud_prior import surface_shift
from uav_ugv_fusion.cloud_reuse import ReusingCloudReceiver, SurfaceBlend
from uav_ugv_fusion.escort_navigation import GroundGrid
from uav_ugv_fusion.geometry import transform_points
from uav_ugv_fusion.ground_registration import (
    encode_aerial_observation,
    receive_observation,
    receiver_support_header,
)
from uav_ugv_fusion.lidar_projection import ue_body_world_ned
from uav_ugv_fusion.navigation_evidence import native_ray_groups
from uav_ugv_fusion.navigation_profile import resolve_profile
from uav_ugv_fusion.recording import snapshot_camera
from uav_ugv_fusion.registration_observation import calibrated_camera_in_body
from uav_ugv_fusion.spatial_inputs import native_geometry

ASSETS = Path(os.environ.get("FUSION_ASSETS", ROOT / "assets")).resolve()
RAW = ASSETS / "trajectory/dataset/recordings"
AGENTS = dict(ugv="Husky1", uav="Drone1")
PAPER = configuration("rural", "full_reuse")
CFG, MAPPING, _ = resolve_profile(
    PAPER, ROOT, ROOT / "outputs", **selection("full_reuse", "site_03")
)
GRID = CFG["ground"]
COST = np.array(GRID["class_cost"])
EXPECTED_PACKET = "3141a7715a56e1d4664139fb363968c3c06f29fc8f7530309fc879c82f904841"
EXPECTED_COST = "081c6b7cb20477e752751be545ad45d1633b678f31550c4d697f566231ec9844"


def infer(session, frame, registry, heads):
    directory = RAW / session
    obs, cal, cams, _, files = load_pair(directory, frame)
    views = {}
    for name, agent in AGENTS.items():
        filename = f"{session}_{frame}_{name}.npz"
        inputs = ASSETS / "fullpoint/e2e/inputs" / filename
        features = ASSETS / "spatial_pipeline/e2e/features" / filename
        files.extend([inputs, features])
        model = heads[name]
        with np.load(inputs) as f, np.load(features) as h, torch.inference_mode():
            data = {k: f[k] for k in f}
            patches = torch.as_tensor(h["patch"].astype("float32")[None])
            projected = hasattr(model, "forward_projected")
            args = frame_args(
                data,
                patches,
                model=model,
                device="cpu",
                rgb_projection=model.rgb if projected else None,
            )
            prob = (
                (model.forward_projected(*args) if projected else model(*args))
                .softmax(1)
                .numpy()
            )
        cam = cams[agent]
        pose = ue_body_world_ned(cam)
        geom = native_geometry(
            obs[agent],
            cam,
            cal["local_ned_origins_ue_cm"][agent],
            pose[:3, 3],
            width=752,
            height=480,
        )
        assert np.array_equal(data["ray_index"], geom["ray_index"])
        mount = calibrated_camera_in_body(cam)
        body = transform_points(geom["points_camera"], mount)
        use = np.ones(len(body), bool)
        if name == "ugv":
            use = (
                data["rgb_visible"]
                & (np.linalg.norm(body, axis=1) <= 50)
                & (np.abs(np.arctan2(body[:, 1], body[:, 0])) <= np.pi / 4)
            )
        views[name] = dict(
            body=body[use],
            probability=prob[use],
            body_pose=pose,
            gravity_body=pose[:3, :3].T @ np.array([0.0, 0.0, 1.0]),
            geometry={"points_camera": geom["points_camera"][use]},
            camera_in_body=mount,
            k=snapshot_camera(cam)[1],
        )
    for path in files:
        registry[str(path.relative_to(ASSETS))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
    return views


def feed(unit, item, identity, corrected=True):
    now = item.stamp
    unit.ingest(*item.ground, 0, identity, now, now)
    if item.packet["placed"] is not None:
        xyz = item.packet["placed"]
        if corrected:
            xyz = xyz + item.shift
        event = unit.ingest(xyz, item.packet["probability"], 1, identity, now, now)
        assert event["action"] == "consumed"


def rays(item):
    folder = RAW / item.row["session"]
    raw, cal, cams, _, _ = load_pair(folder, item.row["frame"])
    ground = raw["Husky1"]
    origins = cal["local_ned_origins_ue_cm"]["Husky1"]
    geom = native_geometry(
        ground, cams["Husky1"], origins, item.pose[:3, 3], width=752, height=480
    )
    xyz = transform_points(geom["points_camera"], item.raw["ugv"]["camera_in_body"])
    use = (
        geom["rgb_visible"]
        & (np.linalg.norm(xyz, axis=1) <= 50)
        & (abs(np.arctan2(xyz[:, 1], xyz[:, 0])) <= np.pi / 4)
    )
    assert np.array_equal(xyz[use], item.raw["ugv"]["body"])
    groups = native_ray_groups(
        ground, {k: geom[k][use] for k in ("chunk_index", "geometric_quality")}, origins
    )
    return dict(world=item.ground[0], ray_groups=groups)


def full_pair(db):
    row = db.rows[0]
    index = int(row["frame"])
    assert index == 0
    views = infer(row["session"], row["frame"], db.inputs, db.heads)
    g, a = views["ugv"], views["uav"]
    all_returns = np.arange(len(a["body"]))
    rel = np.linalg.inv(g["body_pose"]) @ a["body_pose"]
    rng = np.random.default_rng(
        [db.rolling["modes"]["cooperative"]["simulation_constraints"]["seed"], 1, index]
    )
    vec = rng.normal(size=3)
    m = rel[:3, 3] + np.cbrt(
        0.18**3 + rng.random() * (0.20**3 - 0.18**3)
    ) * vec / np.linalg.norm(vec)
    wire, _ = encode_aerial_observation(
        dict(a, reg=receiver_support_header(a["gravity_body"])),
        all_returns,
        2.0,
        index,
        CFG["scout"]["wire_codec"],
    )
    packet = receive_observation(
        db.receiver, g, wire, index, 2.0, CFG, relative_translation=m
    )
    check = EXPECTED_PACKET
    assert packet["sha256"] == check and packet["registration"]["accepted"]
    assert len(packet["placed"]) == len(all_returns) == len(packet["probability"])
    pose = g["body_pose"]
    off = surface_shift(packet["registration"], pose, CFG["fusion"]["support_error_m"])
    return SimpleNamespace(
        row=row,
        pose=pose,
        stamp=float(row["time"]),
        packet=packet,
        raw=views,
        ego=dict(xyz=pose[:3, 3], yaw=np.arctan2(pose[1, 0], pose[0, 0])),
        ground=(transform_points(g["body"], pose), g["probability"]),
        shift=off,
        measured=m,
    )


def main():
    torch.set_num_threads(1)
    cfg = json.loads((ROOT / "configs/fullpoint/config.json").read_text())
    row = dict(session=cfg["validation_session"], frame="000000", time=0.0)
    paths = dict(
        ugv=ASSETS / "semantic_navigation/current_v2/heads/full/ugv.pt",
        uav=ASSETS / "fullpoint/e2e/heads/full/uav.pt",
    )
    heads = {
        k: load_semantic_checkpoint(path, device="cpu") for k, path in paths.items()
    }
    receiver = SimpleNamespace(registration_runtime=CFG["registration_runtime"])
    receiver.register = lambda *a, **kw: Perception.register(receiver, *a, **kw)
    db = SimpleNamespace(
        heads=heads, inputs={}, rows=[row], receiver=receiver, rolling=PAPER
    )
    item = full_pair(db)
    goal_file = RAW / row["session"] / "render/000018/snapshot.json"
    target = next(
        c
        for c in json.loads(goal_file.read_text())["request"]["cameras"]
        if c["name"] == "Husky1"
    )
    goal = np.array(target["vehicle_position_cm"][:2]) / 100.0
    center = item.pose[:3, 3]
    policy = SurfaceBlend(
        json.loads((ROOT / "configs/association.json").read_text()), "equal"
    )
    unit = ReusingCloudReceiver(
        MAPPING,
        CFG["fusion"],
        GRID,
        policy,
        {item.stamp: item.ego}.get,
        mode="equal",
        library=LIBRARY,
    )
    feed(unit, item, 0, True)
    snap = unit.navigation_snapshot(item.stamp, GroundGrid.bounds(center, GRID), COST)
    snap["ramp_observation"] = rays(item)
    grid = GroundGrid(snap, center, GRID)
    grid.planning_yaw = float(np.arctan2(item.pose[1, 0], item.pose[0, 0]))
    path = grid.path(center, goal, CFG["goal_tolerance_m"])
    cost = hashlib.sha256(grid.cost.tobytes()).hexdigest()
    report = dict(
        returns=len(item.packet["placed"]),
        inliers=item.packet["registration"]["inliers"],
        path_nodes=len(path),
        cost_sha256=cost,
        archived_cost_match=(cost == EXPECTED_COST),
        wire_sha256=item.packet["sha256"],
    )
    print(json.dumps(report, indent=2))
    # Parallel fits can move float32 costs by a few ULPs. Keep the raw digest
    # visible and check the reported categorical grid and path separately.
    graph = np.where(
        grid.stages["raw_blocked"],
        3,
        np.where(~np.isfinite(grid.cost), 2, np.where(grid.observed_ground, 1, 0)),
    )
    assert (
        hashlib.sha256(graph.astype("<i8").tobytes()).hexdigest()
        == "156eb71c6a9206fbd5a6fd59d13af71ea839250651bedc60c65513ce80c903a2"
    )
    assert (
        hashlib.sha256(np.asarray(path, dtype="<f8").tobytes()).hexdigest()
        == "5ed7c94df35521429dd85b2855ab530830dfdf1fb62611a3b5621faf3c9659e2"
    )
    assert (report["returns"], report["inliers"], report["path_nodes"]) == (
        116663,
        6739,
        47,
    )


if __name__ == "__main__":
    main()
