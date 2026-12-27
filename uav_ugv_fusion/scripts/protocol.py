"""Per-exposure odometry and full-cloud registration used in the driving experiments."""

from bisect import bisect_left
from collections import deque
import hashlib
import inspect
import json
from pathlib import Path
import struct
import textwrap
import threading
from time import perf_counter

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

VEHICLES = ("Husky1", "Drone1")
CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class Attitudes:
    """Reuse the two controllers' native odometry messages, on each vehicle's own clock."""

    def __init__(self, out):
        self.samples = {name: deque(maxlen=1024) for name in VEHICLES}
        self.changed = threading.Condition()
        self.file = (out / "attitudes.jsonl") if out else None

    def record(self, name, state):
        stamp = int(state["timestamp"])
        values = state["kinematics_estimated"]["orientation"]
        q = [values[k + "_val"] for k in "xyzw"]
        if not np.isfinite(q).all() or not 0.99 <= np.linalg.norm(q) <= 1.01:
            raise ValueError("Invalid onboard orientation")
        with self.changed:
            seq = self.samples[name]
            if seq and seq[-1][0] >= stamp:
                return
            seq.append((stamp, q))
            # Preflight RPCs may precede creation of the navigation output directory.
            if self.file and self.file.parent.is_dir():
                with self.file.open("a") as f:
                    f.write(json.dumps([name, stamp, q]) + "\n")
            self.changed.notify_all()

    def at(self, name, stamp):
        with self.changed:
            seq = self.samples[name]
            self.changed.wait_for(lambda: seq and seq[-1][0] >= stamp, timeout=0.32)
            samples = list(seq)
        return interpolate(samples, stamp)


def interpolate(samples, stamp):
    i = bisect_left(samples, stamp, key=lambda x: x[0])
    if i < len(samples) and samples[i][0] == stamp:
        return np.asarray(samples[i][1]), (stamp, stamp)
    if i == 0 or i == len(samples):
        return None, None
    (a, qa), (b, qb) = samples[i - 1 : i + 1]
    if b - a > 300_000_000:
        return None, (a, b)
    q = Slerp([0.0, 1.0], Rotation.from_quat([qa, qb]))((stamp - a) / (b - a)).as_quat()
    return q, (a, b)


def observe(online, out):
    from teleop.rpc import RPC
    from uav_ugv_fusion import ground_registration

    history = Attitudes(out)
    original_call = RPC.call
    original_snapshot = online.navigation_snapshot
    original_receive = online.receive_observation
    original_decode = ground_registration.decode_observation
    local = threading.local()

    def call(client, method, *args):
        state = original_call(client, method, *args)
        if (
            method in ("getCarState", "getMultirotorState")
            and args
            and args[0] in VEHICLES
        ):
            history.record(args[0], state)
        return state

    def snapshot(client, request, folder, *args, **kwargs):
        manifest = original_snapshot(client, request, folder, *args, **kwargs)
        if "joint_trigger_ns" in manifest:
            row = json.loads(
                (folder / "native_poses.json").read_text(encoding="utf-8-sig")
            )
            assert row["trigger_ns"] == int(manifest["joint_trigger_ns"])
            assert row["frame"] == manifest["shutter_frame"]
            online.append(
                out / "native_poses.jsonl", dict(identity=int(folder.name), **row)
            )
        return manifest

    def decode(wire):
        cloud, image = original_decode(wire)
        body = cloud["body"]
        chosen = np.linspace(0, len(body) - 1, min(512, len(body)), dtype=int)
        chosen = chosen[cloud["probability"][chosen].argmax(axis=1) != 20]
        local.points = np.asarray(body[chosen], dtype=np.float32)
        return cloud, image

    def receive(perception, ground, wire, identity, stamp, config, **kwargs):
        local.points = None
        result = original_receive(
            perception, ground, wire, identity, stamp, config, **kwargs
        )
        folder = out / "geometry_samples"
        folder.mkdir(exist_ok=True)
        assert local.points is not None
        np.save(folder / f"{identity:06d}.npy", local.points, allow_pickle=False)
        online.append(
            out / "sample_source.jsonl",
            dict(
                frame=identity,
                points=len(local.points),
                body_sha256=hashlib.sha256(local.points.tobytes()).hexdigest(),
                wire_sha256=hashlib.sha256(wire).hexdigest(),
            ),
        )
        return result

    RPC.call = call
    online.navigation_snapshot = snapshot
    online.receive_observation = receive
    ground_registration.decode_observation = decode


def at_time(samples, query):
    times = [s["ns"] for s in samples]
    index = bisect_left(times, query)
    if index >= len(times) or (index == 0 and times[0] != query):
        raise ValueError("Odometry history does not bracket the requested time")
    right = samples[index]
    if right["ns"] == query:
        return right, right, 0.0, right["pose"]
    left = samples[index - 1]
    fraction = (query - left["ns"]) / (right["ns"] - left["ns"])
    poses = np.asarray([left["pose"], right["pose"]])
    q = Slerp([0.0, 1.0], Rotation.from_quat(poses[:, 3:]))(fraction).as_quat()
    p = (1.0 - fraction) * poses[0, :3] + fraction * poses[1, :3]
    return left, right, fraction, [*p, *q]


def use_local_gravity(perception):
    import escort_perception

    src = textwrap.dedent(inspect.getsource(perception.predict))
    anchor = "        full_rgb=read_native_rgb(folder,name,cameras[name])"
    for expr, count in [
        ("tb[:3,:3].T@np.array([0.,0.,1.])", 2),
        ("tb[:3, :3].T @ np.array([0., 0., 1.])", 1),
    ]:
        assert src.count(expr) == count
        src = src.replace(expr, "down")
    assert src.count(anchor) == 1
    src = src.replace(
        anchor,
        "        down = np.asarray(cameras[name].get('navigation_down', tb[2,:3]))\n"
        + anchor,
    )
    ns = {}
    exec(
        compile(src, "<gravity from local odometry>", "exec"),
        escort_perception.__dict__,
        ns,
    )
    perception.predict = ns["predict"]
    return hashlib.sha256(src.encode()).hexdigest()


def install_delayed(online, sensor, settings, out):
    offset = -20000000
    clock = sensor.CooperationChannel.air_timestamp
    model = sensor.CooperationChannel(settings, out)
    assert settings["clock_sync"]["enabled"] and model.clock_sign == -1 and offset < 0
    sensor.CooperationChannel.air_timestamp = lambda channel, t: clock(model, t)

    observe(online, out)
    snapshot = online.navigation_snapshot

    def capture(client, request, folder, *args, **kwargs):
        if not folder.name.isdecimal():
            return snapshot(client, request, folder, *args, **kwargs)
        names = [
            camera["name"]
            for camera in request["cameras"]
            if camera["name"] != "Overview"
        ]
        assert len(names) == 1 and names[0] in ("Drone1", "Husky1")
        manifest = snapshot(
            client, dict(request, local_odometry_shutter=True), folder, *args, **kwargs
        )
        assert "joint_trigger_ns" not in manifest
        record = json.loads(
            (folder / "local_odometry.json").read_text(encoding="utf-8-sig")
        )
        camera = next(
            c for c in manifest["request"]["cameras"] if c["name"] == names[0]
        )
        exposure = record["exposure_ns"]
        samples = record["samples"]
        exact = samples[-1]
        assert (
            exact["ns"]
            == exact["source_ns"]
            == exposure
            == int(camera["pose_airlib_ns"])
        )
        assert exact["frame"] == record["frame"]
        # Touch the packet clock at the same point in acquisition as the previous driver.
        packet_clock_ns = round(clock(model, exposure) * 1e9)
        query = exposure + offset
        left, right, weight, pose = at_time(samples, query)
        camera["navigation_down"] = Rotation.from_quat(pose[3:]).as_matrix()[2].tolist()
        online.append(
            out / (names[0] + "_odometry.jsonl"),
            dict(
                identity=int(folder.name),
                frame=record["frame"],
                exposure_ns=exposure,
                query_ns=query,
                packet_clock_ns=packet_clock_ns,
                left=left,
                right=right,
                weight=weight,
                pose=pose,
                exact=exact,
                down=camera["navigation_down"],
                camera_read_ns=record["camera_read_ns"],
            ),
        )
        return manifest

    online.navigation_snapshot = capture


def install_exact(online, sensor, settings, out):
    model = sensor.CooperationChannel(settings, out)
    clock = sensor.CooperationChannel.air_timestamp
    # Use one timing model for the local query and the aerial wire timestamp.
    # Its origin is the first task-camera exposure. The frozen seed gives an earlier lookup.
    assert not settings["clock_sync"]["enabled"] or model.clock_sign == -1

    def wire_stamp(channel, epoch):
        return clock(model, epoch)

    sensor.CooperationChannel.air_timestamp = wire_stamp

    observe(online, out)
    snapshot = online.navigation_snapshot

    def take(client, request, folder, *args, **kwargs):
        if not folder.name.isdecimal():
            return snapshot(client, request, folder, *args, **kwargs)
        cams = [c["name"] for c in request["cameras"] if c["name"] != "Overview"]
        assert len(cams) == 1 and cams[0] in ("Drone1", "Husky1")
        manifest = snapshot(
            client, dict(request, local_odometry_shutter=True), folder, *args, **kwargs
        )
        assert "joint_trigger_ns" not in manifest
        record = json.loads(
            (folder / "local_odometry.json").read_text(encoding="utf-8-sig")
        )
        cam = next(c for c in manifest["request"]["cameras"] if c["name"] == cams[0])
        t = record["exposure_ns"]
        samples = record["samples"]
        exact = samples[-1]
        assert (
            exact["ns"] == t == int(cam["pose_airlib_ns"])
            and exact["frame"] == record["frame"]
        )
        assert exact["source_ns"] == t
        target = (
            round(clock(model, t) * 1e9) if settings["clock_sync"]["enabled"] else t
        )
        left, right, fraction, pose = at_time(samples, target)
        if settings["clock_sync"]["enabled"]:
            assert 3_000_000 <= abs(target - t) <= 5_000_000
        cam["navigation_down"] = Rotation.from_quat(pose[3:]).as_matrix()[2].tolist()
        online.append(
            out / (cams[0] + "_odometry.jsonl"),
            dict(
                identity=int(folder.name),
                frame=record["frame"],
                exposure_ns=t,
                query_ns=target,
                left=left,
                right=right,
                weight=fraction,
                pose=pose,
                exact=exact,
                down=cam["navigation_down"],
                camera_read_ns=record["camera_read_ns"],
            ),
        )
        return manifest

    online.navigation_snapshot = take


def observe_inputs(online, perception, out):
    """Bind the gravity actually passed into registration to the original packet."""
    current = threading.local()
    register = perception.register
    receive = online.receive_observation

    def inputs(self, ground, air, *args, **kwargs):
        result = register(self, ground, air, *args, **kwargs)
        current.gravity = dict(
            ground_down=ground["gravity_body"].tolist(),
            air_down=air["reg"]["cloud_gravity"].tolist(),
        )
        return result

    def packet(receiver, ground, wire, identity, stamp, cfg, *, relative_translation):
        current.gravity = None
        result = receive(
            receiver,
            ground,
            wire,
            identity,
            stamp,
            cfg,
            relative_translation=relative_translation,
        )
        full = hashlib.sha256(struct.pack("!3d", *relative_translation))
        full.update(wire)
        online.append(
            out / "solver_inputs.jsonl",
            dict(
                frame=identity,
                wire_sha256=full.hexdigest(),
                payload_sha256=hashlib.sha256(wire).hexdigest(),
                **current.gravity,
            ),
        )
        return result

    perception.register = inputs
    online.receive_observation = packet


def direct_odometry(online, perception, out):
    local_q = {"Drone1": {}, "Husky1": {}}
    append = online.append
    encode = online.encode_aerial_observation

    def record(file, row):
        if file.name in ("Drone1_odometry.jsonl", "Husky1_odometry.jsonl"):
            name = file.name.split("_")[0]
            local_q[name][row["identity"]] = row["pose"][3:]
        return append(file, row)

    def transmit(own, ids, stamp, sequence, *args, **kwargs):
        q = np.asarray(local_q["Drone1"][sequence], dtype="<f8")
        parcel = dict(own, reg=dict(own["reg"], exposure_odometry_xyzw=q))
        return encode(parcel, ids, stamp, sequence, *args, **kwargs)

    def register(self, ground, air, *args, translation_prior=None, **kwargs):
        tick = perf_counter()
        qg = local_q["Husky1"][air["sequence"]]
        qa = air["reg"]["exposure_odometry_xyzw"]
        rotation = (Rotation.from_quat(qg).inv() * Rotation.from_quat(qa)).as_matrix()
        fit = np.eye(4)
        fit[:3, :3] = rotation
        fit[:3, 3] = translation_prior[0]
        return dict(
            method="two_exposure_onboard_odometry",
            execution_site="ground_receiver",
            accepted=True,
            rejection_reasons=[],
            air_wire_q=qa.tolist(),
            ground_local_q=qg,
            candidate_t_ugv_body_uav_body=fit.tolist(),
        ), dict(
            ground_registration_prepare_ms=0.0,
            registration_compute_ms=(perf_counter() - tick) * 1000,
        )

    online.append = record
    online.encode_aerial_observation = transmit
    perception.register = register


def full_observation(self, own, scan_ns, now, frame, pose, beacon):
    """Transmit every fresh, healthy observation at the original acquisition cadence."""
    import numpy as np

    age = now - scan_ns / 1e9
    count = len(own["body"])
    fresh = (
        -self.settings["future_tolerance_s"] <= age <= self.settings["max_scan_age_s"]
    )
    newer = self.last_scan_ns is None or scan_ns > self.last_scan_ns
    if fresh and newer:
        self.last_scan_ns = scan_ns
    valid = fresh and newer and own["image_health"]["healthy"] and count >= 64
    info = dict(
        policy="all_valid_full",
        decision_site="aircraft",
        useful=bool(valid),
        reason="every_valid_scan" if valid else "invalid_scan",
        scan_end_ns=scan_ns,
        scan_age_s=age,
        returns=count,
        logical_keyframe=True,
        payload="full",
        payload_points=count if valid else 0,
        receipt=None if beacon is None else beacon[3],
    )
    indices = np.arange(count if valid else 0, dtype=np.intp)
    return indices, info, None


def install_receiver(online, arm, library):
    import numpy as np
    from uav_ugv_fusion import navigation_layers
    from uav_ugv_fusion.cloud_prior import surface_shift
    from uav_ugv_fusion.cloud_reuse import ReusingCloudReceiver, SurfaceBlend
    from uav_ugv_fusion.observation_terrain import ego_at_exposure

    mode = "entropy" if arm == "entropy" else "equal"
    rule = SurfaceBlend(json.loads((CONFIGS / "association.json").read_text()), mode)
    receive = online.receive_observation
    state = {}

    class Worker(online.GroundRegistrationWorker):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            state["controller"] = self.controller

    def factory(mapping, fusion, ground):
        def pose_at(stamp):
            return ego_at_exposure(
                state["controller"].records,
                stamp,
                fusion["aerial_ego_echo"]["max_bracket_s"],
            )

        return ReusingCloudReceiver(
            mapping, fusion, ground, rule, pose_at, mode=mode, library=library
        )

    def placed(perception, ground, wire, identity, stamp, cfg, *, relative_translation):
        if arm == "solo":
            raise RuntimeError("Unexpected airborne input in solo mode")
        result = receive(
            perception,
            ground,
            wire,
            identity,
            stamp,
            cfg,
            relative_translation=relative_translation,
        )
        reg = result["registration"]
        if reg["accepted"]:
            estimate = surface_shift(
                reg, ground["body_pose"], cfg["fusion"]["support_error_m"]
            )
            shift = np.zeros(3) if arm == "no_shift" else estimate
            result["placed"] += shift
            reg["navigation_surface_shift_world_m"] = shift.tolist()
            reg["navigation_estimated_shift_world_m"] = estimate.tolist()
        return result

    online.GroundRegistrationWorker = Worker
    online.receive_observation = placed
    navigation_layers.ProjectedTerrainReceiver = factory
