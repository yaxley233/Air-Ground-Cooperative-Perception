"""Rebuild the paired planning queries from the archived six start windows."""

import csv, json, argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import numpy as np
from scipy.spatial import cKDTree
import hashlib
import os
from uav_ugv_fusion.escort_navigation import GroundGrid
from uav_ugv_fusion.cloud_reuse import SurfaceBlend, ReusingCloudReceiver
from evaluation.blockage import point_sets, reference_masks, compare, visited

PKG = Path(__file__).resolve().parents[2]
BASE = (
    Path(os.environ.get("FUSION_ARCHIVE", Path.cwd())).resolve()
    / "uav_ugv_fusion/artifacts/2026-12-25_full_controls_v1"
)
HERE = Path(os.environ.get("FUSION_RESULTS", Path.cwd() / "outputs"))
LIB = PKG / "runtime/navigation/libcloud_reuse.so"
SESSIONS = [
    ("spatial", "origin", 1),
    ("constrained", "origin", 1),
    ("constrained", "site_03", 1),
    ("spatial", "site_03", 1),
    ("spatial", "site_05", 1),
    ("constrained", "site_05", 1),
]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def sha(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def lines(file):
    with file.open() as f:
        return [json.loads(x) for x in f]


PROBE = BASE / "probes"
DEST = HERE / "blockage"
ARMS = ("no_shift", "equal", "ref", "fix_z", "fix_xy")
SCORED = ARMS[:3]


def archived_queries():
    with (BASE / "results/probe_queries.csv").open() as f:
        return {(r["driver"], r["route"], int(r["seq"])): r for r in csv.DictReader(f)}


def savecsv(p, rows):
    with p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def inputs(run):
    def by_key(name):
        items = lines(run / (name + ".jsonl"))
        rec = {r["frame"]: r for r in items}
        assert len(items) == len(rec)
        return rec

    ev = by_key("aerial_events")
    return (
        ev,
        by_key("ground_exposures"),
        by_key("air_exposures"),
        by_key("sample_source"),
    )


def positions(run, r, points, records, own):
    ev, ground, air, samples = records
    i = r["identity"]
    e = ev.pop(i)
    assert (
        e["accepted"]
        and e["stamp"] == r["stamp"]
        and e["ground_reference_stamp"] == ground[i]["stamp"]
    )
    assert (
        e["packet_value"]["payload"] == "full"
        and e["processed_points"] == len(points) == e["points"]
    )
    reg = e["registration"]
    g, a = [np.array(x[i]["body_pose"]) for x in (ground, air)]
    measurement = np.asarray(e["relative_position_measurement_m"])
    estimate, applied = np.asarray(r["shift"])
    fit = np.array(reg["applied_t_ugv_body_uav_body"])
    assert np.array_equal(measurement, fit[:3, 3])
    delta = np.asarray(reg["fitted_offset_m"])
    np.testing.assert_allclose(
        estimate,
        g[:3, :3] @ delta * min(1.0, 0.20 / np.linalg.norm(delta)),
        atol=1e-12,
        rtol=0,
    )
    assert np.array_equal(estimate, reg["navigation_estimated_shift_world_m"])
    assert np.array_equal(applied, reg["navigation_surface_shift_world_m"])
    assert np.array_equal(applied, estimate if own == "equal" else np.zeros(3))
    body = np.load(run / f"geometry_samples/{i:06d}.npy", allow_pickle=False)
    assert sha(body) == samples[i]["body_sha256"]
    w = g @ fit
    proj = body @ w[:3, :3].T + w[:3, 3] + applied
    sample_dist = cKDTree(points).query(proj)[0]
    assert (sample_dist == 0).all()
    error = w[:3, 3] - a[:3, 3]
    assert 0.18 - 1e-10 <= np.linalg.norm(error) <= 0.20 + 1e-10
    variants = point_sets(points, applied, estimate, g, a, measurement)
    assert np.array_equal(variants[own], points)
    stats = dict(
        packet=i,
        samples=len(body),
        wire=e["sha256"],
        error_ned_z_m=float(error[2]),
        error_m=float(np.linalg.norm(error)),
        remaining_m=float(np.linalg.norm(error + estimate)),
    )
    return variants, stats


def length(line):
    return (
        float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
        if len(line)
        else None
    )


def path_metrics(grid, path, center, goal):
    mask = visited(grid, path)
    known = grid.observed_ground
    assert not (mask & ~np.isfinite(grid.cost)).any()
    if len(path):
        assert (
            np.linalg.norm(path[-1] - goal) <= 1.0 + 1e-9
            and np.linalg.norm(path[0] - center[:2]) <= 0.25 * 0.71
        )
    return dict(
        found=int(bool(len(path))),
        length_m=length(path),
        goal_free=int(grid.path_diagnostics["exact_goal_free"]),
        targets=grid.path_diagnostics["target_cells"],
        cells=int(mask.sum()),
        unseen=int((mask & ~known & ~grid.stages["footprint"]).sum()),
        path_sha=sha(path),
    )


def local_heights(snap, grid, planes, n):
    # The first n points in all three clouds are exactly the same UGV returns.
    pts = snap["points_world"][:n]
    ij = grid.indices(pts[:, :2])
    xy = grid.origin + (ij + 0.5) * grid.cell
    cells = tuple(ij.T)
    ab = planes.reshape(grid.cost.shape + (3,))[cells]
    height = -pts[:, 2] - (ab[:, 2] + (ab[:, :2] * (pts[:, :2] - xy)).sum(axis=1))
    return height, grid.stages["terrain_support"][cells]


def crossing(snap, grids, coeff, record, examples):
    """Conservative subset of step-like disagreements with a traceable point."""
    n = snap["ref"]["cloud_counts"]["car"]
    ref = grids["ref"]
    h0, s0 = local_heights(snap["ref"], ref, coeff["ref"], n)
    cls0 = snap["ref"]["label"][:n]
    inds = ref.indices(snap["ref"]["points_world"][:n, :2])
    out = {}
    heights = {
        key: local_heights(snap[key], grids[key], coeff[key], n)
        for key in ("no_shift", "equal")
    }
    eligible, _ = reference_masks(ref)
    for k in ("no_shift", "equal"):
        b = grids[k]
        assert np.array_equal(
            snap[k]["points_world"][:n], snap["ref"]["points_world"][:n]
        )
        h1, s1 = heights[k]
        # Predicted ground classes used to fit the ramp, unchanged in both clouds.
        # Require two such points in one native cell, enough to trigger the obstacle rule.
        witnesses = s0 & s1 & (h0 >= -0.15) & (h0 <= 0.25) & (h1 > 0.25) & (h1 < 1.15)
        witnesses &= (cls0 == snap[k]["label"][:n]) & np.isin(cls0, [1, 3, 15])
        counts = np.zeros_like(ref.cost, int)
        np.add.at(counts, tuple(inds[witnesses].T), 1)
        out[k] = (
            (counts >= 2)
            & b.stages["raw_blocked"]
            & ~b.stages["steep"]
            & ~ref.stages["raw_blocked"]
        )
        sample = witnesses & (eligible & out[k])[tuple(inds.T)]
        for j in np.flatnonzero(sample):
            x, y, z = snap["ref"]["points_world"][j]
            ix, iy = inds[j]
            item = dict(
                **record,
                arm=k,
                i=int(ix),
                j=int(iy),
                ugv_point=int(j),
                x_m=float(x),
                y_m=float(y),
                z_ned_m=float(z),
                reference_class=int(cls0[j]),
                reference_height_m=float(h0[j]),
            )
            for key, (h, valid) in heights.items():
                item[key + "_class"] = int(snap[key]["label"][j])
                item[key + "_height_m"] = float(h[j]) if valid[j] else ""
                item[key + "_raw"] = int(grids[key].stages["raw_blocked"][ix, iy])
            examples.append(item)
    return out


def run_session(job):
    old_queries = archived_queries()
    g, site, rep = job
    folder = PROBE / "groups" / g
    tag = load(folder / "slots" / f"{site}_r{rep}.json")["run"]
    run = folder / "runs" / tag
    raw = PROBE / "raw" / g / tag
    cfg = load(run / "config.json")
    grd = cfg["ground"]
    assert (
        grd["grid_m"] == 0.25
        and grd["obstacle_inflation_m"] == grd["car_radius_m"] == 0.55
    )
    assert (
        cfg["max_wall_s"] == 32
        and cfg["goal_tolerance_m"] == 1
        and grd["step_m"] == 0.25
    )
    assert grd["unknown_cost"] == 4.0 and not grd.get("require_observed_ground")
    assert grd["precise_goal_region"] and grd["traversability_rule"] == "design_v4"
    own = "equal" if g == "constrained" else "no_shift"
    receipt = load(run / "cloud_receipt.json")
    assert (
        receipt["shift"] == (own == "equal")
        and receipt["full"]
        and receipt["fusion"] == "equal"
    )
    assert receipt["library"] == digest(LIB) and receipt["receiver_derived_support"]
    assert not load(run / "trace_writer.json")["dropped"]
    mapping = load(run / "mapping.json")
    # Resolve historical machine-specific library paths in this checkout.
    for field in ("planner_library", "terrain_library"):
        grd[field] = str(PKG / "runtime/navigation" / Path(grd[field]).name)
    for section, field in ((mapping, "surface_library"), (cfg["fusion"], "library")):
        section[field] = str(PKG / "runtime/offroad" / Path(section[field]).name)
    policy = SurfaceBlend(load(PKG / "configs/association.json"), "equal")
    assert policy.params["max_age_s"] == 3.0
    units = {
        k: ReusingCloudReceiver(
            mapping,
            cfg["fusion"],
            grd,
            policy,
            lambda t: pose,
            mode="equal",
            library=LIB,
        )
        for k in ARMS
    }
    cost = np.array(grd["class_cost"], float)
    records = inputs(run)
    frames = lines(run / "online_frames.jsonl")
    pubs = {r["version"]: r for r in lines(run / "navigation_trace/publications.jsonl")}
    goals = load(run / "goals.json")["goals_world_xy"]
    controls = lines(run / "controls.jsonl")
    assert not any(c["collisions"]["Husky1"]["has_collided"] for c in controls)
    stamps = np.array([c["simulation_s"] for c in controls])
    positions_xy = np.array([c["ground"][:2] for c in controls])
    assert np.all(np.diff(stamps) >= 0)
    # Tap the native aggregator's plane coefficients, with the original arguments and result.
    import uav_ugv_fusion.navigation_terrain_native as native

    aggregate = native.aggregate

    def capture(*args):
        if selected and arm in SCORED:
            coeff[arm] = args[8]["coefficients"]
        return aggregate(*args)

    native.aggregate = capture
    seq = 0
    rows = []
    packets = []
    evidence = []
    compact = []
    examples = []
    for r in lines(raw / "index.jsonl"):
        if "input" in r:
            with np.load(raw / r["input"], allow_pickle=False) as scan:
                points, prob = scan["xyz"], scan["probability"]
            if r["source"]:
                variants, p = positions(run, r, points, records, own)
                packets.append(dict(driver=g, route=site, **p))
            else:
                current = points
                variants = dict.fromkeys(ARMS, points)
            for key, u in units.items():
                action = u.ingest(
                    variants[key],
                    prob,
                    r["source"],
                    r["identity"],
                    r["stamp"],
                    r["now"],
                )
                assert action["action"] == r["action"] == "consumed"
            continue
        seq += 1
        frame = frames[seq - 1]
        pub = pubs[frame["map_version"]]
        assert seq == r["seq"] and frame["map_time_s"] == r["now"]
        assert (
            frame["goal_index"] == pub["goal_index"]
            and goals[pub["goal_index"]] == pub["goal"]
        )
        goal = np.array(pub["goal"])
        center = np.array(r["center"])
        now = r["now"]
        pose = r["pose"]
        fresh = r["air"] is not None
        selected = bool(packets and (seq % 12 == 0 or seq == len(frames)))
        old = old_queries.get((g, site, seq))
        assert selected == (old is not None)
        bounds = GroundGrid.bounds(center, grd)
        snaps = {k: u.navigation_snapshot(now, bounds, cost) for k, u in units.items()}
        assert all(("aerial_projection_receipt" in s) == fresh for s in snaps.values())
        if fresh:
            assert (
                r["air"]["identity"] == packets[-1]["packet"]
                and 0 <= now - units[own].stamp <= 3.0
            )
        with np.load(raw / r["rays"], allow_pickle=False) as ray:
            groups = [
                dict(origin=o, indices=ix, age_s=float(t))
                for o, ix, t in zip(
                    ray["origins"],
                    np.split(ray["indices"], np.cumsum(ray["lengths"])[:-1]),
                    ray["ages"],
                )
            ]
        coeff = {}
        grids = {}
        paths = {}
        keys = ARMS if selected else SCORED
        for arm in keys:
            s = snaps[arm]
            s["ramp_observation"] = dict(world=current, ray_groups=groups)
            if r["route"] is not None:
                s["vegetation_route"] = np.array(r["route"])
            if r["ego"] is not None:
                s["air_ego_exposure"] = (r["ego"], cfg["fusion"]["aerial_ego_echo"])
            grid = GroundGrid(s, center, grd)
            grids[arm] = grid
            if arm == own:
                assert (
                    sha(s["points_world"]),
                    sha(grid.stages["raw_blocked"]),
                    sha(grid.cost),
                ) == (r["points_sha"], r["raw_sha"], r["cost_sha"]), (g, site, seq)
            assert (
                np.array_equal(grid.origin, pub["origin"])
                and grid.cell == pub["cell_m"]
            )
            assert np.array_equal(grid.stages["inflated"], ~np.isfinite(grid.cost))
            if packets:
                assert grid.inside(grid.indices(goal))
                path = grid.path(center, goal, 1.0)
                paths[arm] = path
                if selected and arm in ("no_shift", "equal"):
                    assert (
                        old[arm + "_path_sha"] == sha(path)
                        and int(old[arm + "_raw"]) == grid.stages["raw_blocked"].sum()
                    )
        if not fresh:
            assert all(np.array_equal(v.cost, grids[own].cost) for v in grids.values())
        if not packets:
            continue
        ref = grids["ref"]
        allowed, banned = reference_masks(ref)
        ref_path = visited(ref, paths["ref"]) & allowed
        future = visited(ref, positions_xy[stamps >= now]) & ~ref.stages["footprint"]
        record = dict(driver=g, route=site, seq=seq, packet=packets[-1]["packet"])
        witnesses = (
            crossing(snaps, grids, coeff, record, examples)
            if fresh and selected
            else {}
        )
        row = dict(
            driver=g,
            route=site,
            seq=seq,
            version=pub["version"],
            selected=int(selected),
            fresh=int(fresh),
            packet=packets[-1]["packet"],
            age_s=now - units[own].stamp,
            online=int(bool(pub["path"])),
            center_x=center[0],
            center_y=center[1],
            goal_x=goal[0],
            goal_y=goal[1],
            goal_index=pub["goal_index"],
            eligible=int(allowed.sum()),
            ref_banned=int(banned.sum()),
            ref_path=int(ref_path.sum()),
            future=int(future.sum()),
            future_ref=int((future & allowed).sum()),
        )
        if selected:
            assert all(
                float(old[k]) == row[k]
                for k in (
                    "center_x",
                    "center_y",
                    "goal_x",
                    "goal_y",
                    "goal_index",
                    "fresh",
                    "age_s",
                    "online",
                )
            )
        layers = dict(
            eligible=allowed,
            banned=banned,
            ref_path=ref_path,
            future=future,
            foot=ref.stages["footprint"],
        )
        for k in keys:
            v = grids[k]
            closed = ~np.isfinite(v.cost)
            raw_blocked = v.stages["raw_blocked"]
            part = compare(allowed, banned, v)
            part.update(path_metrics(v, paths[k], center, goal))
            part.update(
                path_loss=int((ref_path & closed).sum()),
                on_track=int((future & closed).sum()),
                track_loss=int((future & allowed & closed).sum()),
            )
            if selected and k in ("no_shift", "equal"):
                step = witnesses.get(k, np.zeros_like(allowed))
                part.update(
                    crossed=int((allowed & step).sum()),
                    crossed_free_raw=int(
                        (ref.observed_ground & ~ref.stages["footprint"] & step).sum()
                    ),
                    steep=int((allowed & raw_blocked & v.stages["steep"]).sum()),
                )
                layers[k + "_crossed"] = step
            row.update({k + "_" + label: value for label, value in part.items()})
            if selected:
                for label, layer in [
                    ("closed", closed),
                    ("raw", raw_blocked),
                    ("observed", v.observed_ground),
                ]:
                    layers[k + "_" + label] = layer
        rows.append(row)
        if selected:
            compact.append(
                {label: np.packbits(m, axis=None) for label, m in layers.items()}
            )
            evidence.append(
                dict(
                    driver=g,
                    route=site,
                    seq=seq,
                    origin=ref.origin.tolist(),
                    center=center[:2].tolist(),
                    goal=goal.tolist(),
                    paths={k: paths[k].tolist() for k in SCORED},
                )
            )
        if seq == 12 or seq % 50 == 0:
            print(g, site, seq, flush=True)
    native.aggregate = aggregate
    assert seq == len(frames)
    late = [e for e in records[0].values() if e.get("accepted")]
    assert all(e["completed_wall_ns"] > frames[-1]["published_wall_ns"] for e in late)
    out = HERE / "verification" / f"{g}-{site}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps([rows, packets, evidence]) + "\n")
    np.savez_compressed(
        out / "masks.npz",
        **{k: np.stack([item[k] for item in compact]) for k in compact[0]},
    )
    print("done", g, site, seq, len(rows), len(evidence), flush=True)
    return rows, packets, evidence, compact, examples


def main():
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    DEST.mkdir(exist_ok=False, parents=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(run_session, SESSIONS))
    rows, packets, examples, compact, witnesses = [
        list(chain.from_iterable(parts)) for parts in zip(*results)
    ]
    chosen = [r for r in rows if r["selected"]]
    assert len(chosen) == len(examples) == len(compact) == 60
    assert list(archived_queries()) == [
        (r["driver"], r["route"], r["seq"]) for r in chosen
    ]
    savecsv(DEST / "queries.csv", chosen)
    from collections import Counter

    grouped = Counter(
        (e["driver"], e["route"], e["seq"], e["arm"], e["i"], e["j"]) for e in witnesses
    )
    assert min(grouped.values()) >= 2
    for key in ("no_shift", "equal"):
        assert sum(k[3] == key for k in grouped) == sum(
            r[key + "_crossed"] for r in chosen
        )
    savecsv(DEST / "height_witnesses.csv", witnesses)
    common = [k for k in rows[0] if all(k in r for r in rows)]
    savecsv(DEST / "all_updates.csv", [{k: r[k] for k in common} for r in rows])
    savecsv(DEST / "packets.csv", packets)
    (DEST / "paths.json").write_text(json.dumps(examples, separators=(",", ":")) + "\n")
    np.savez_compressed(
        DEST / "masks.npz",
        **{k: np.stack([item[k] for item in compact]) for k in compact[0]},
    )


if __name__ == "__main__":
    main()
