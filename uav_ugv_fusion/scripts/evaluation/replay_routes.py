"""Recover point errors and travel to each stop from the driving logs."""

from pathlib import Path
import os
import csv
import hashlib
import json
import math
import sys

import numpy as np
import scipy
from scipy.spatial.transform import Rotation

PAPER = Path(os.environ.get("FUSION_ARCHIVE", Path.cwd())).resolve() / "paper"
DEST = Path(os.environ.get("FUSION_RESULTS", Path.cwd() / "outputs")).resolve()

ROOT = PAPER.parent
ART = ROOT / "uav_ugv_fusion/artifacts"
DATA = PAPER / "evidence/full_scan"
FILES = {}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(p):
    FILES[str(p.relative_to(ROOT))] = sha(p)
    return p


def readcsv(name):
    with source(DATA / name).open() as f:
        return list(csv.DictReader(f))


def savecsv(name, rows):
    with (DEST / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def data(p):
    return json.loads(source(p).read_text())


def stream(p, key="frame"):
    rows = [json.loads(s) for s in source(p).read_text().splitlines()]
    rows = [s for s in rows if s.get("bytes", 1)]
    out = {r[key]: r for r in rows}
    assert len(rows) == len(out)
    return out


def upcoming(traj, start):
    # Work with time differences in seconds before interpolation.
    t = np.array([(s[0] - start) / 1e9 for s in traj])
    xy = np.array([s[1:3] for s in traj])
    assert t[0] <= 0 <= t[-1] and np.all(np.diff(t) > 0)
    p = np.vstack(([np.interp(0, t, z) for z in xy.T], xy[t > 0]))
    lengths = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    if lengths[-1] > 12:
        last = np.array([np.interp(12, lengths, z) for z in p.T])
        p = np.vstack((p[lengths < 12], last))
    return p, min(12.0, lengths[-1])


def distance(xy, p):
    d2 = np.sum((xy - p[0]) ** 2, axis=1)
    for a, b in zip(p, p[1:]):
        v = b - a
        if v @ v > 0:
            fraction = np.clip((xy - a) @ v / (v @ v), 0.0, 1.0)
            d2 = np.minimum(d2, np.sum((xy - a - fraction[:, None] * v) ** 2, axis=1))
    return np.sqrt(d2)


def placement(run, score, drive, raw):
    first = {r["packet"]: r for r in data(score / "first_use.json")}
    air, ground = [stream(run / f"{k}_exposures.jsonl") for k in ("air", "ground")]
    ao, go = [
        stream(run / f"{v}_odometry.jsonl", "identity") for v in ("Drone1", "Husky1")
    ]
    events, idx = [
        stream(run / (s + ".jsonl")) for s in ("aerial_events", "sample_source")
    ]
    assert set(events) == set(idx) == {int(p["packet"]) for p in raw}
    assert first.keys() == {int(p["packet"]) for p in raw if p["first_use_s"]}
    rows, errors = [], []
    for r in raw:
        k = int(r["packet"])
        e = events[k]
        assert e["sha256"] == r["wire_sha256"] and e["accepted"] == bool(
            int(r["accepted"])
        )
        sample = np.load(run / f"geometry_samples/{k:06d}.npy", allow_pickle=False)
        assert hashlib.sha256(sample.tobytes()).hexdigest() == idx[k]["body_sha256"]
        pts = sample.astype(float)
        assert len(pts) == int(r["points"])
        a = np.array(air[k]["body_pose"])
        g = np.array(ground[k]["body_pose"])
        world = pts @ a[:3, :3].T + a[:3, 3]
        local = (world - g[:3, 3]) @ g[:3, :3]
        shift = np.array(e["relative_position_measurement_m"])
        for o, s in zip((ao[k], go[k]), ("air", "ground")):
            assert (
                o["query_ns"]
                == int(r[s + "_query_ns"])
                == o["exposure_ns"] - 20_000_000
            )
        odo = (
            Rotation.from_quat(go[k]["pose"][3:]).as_matrix().T
            @ Rotation.from_quat(ao[k]["pose"][3:]).as_matrix()
        )
        odom = np.linalg.norm(pts @ odo.T + shift - local, axis=1) <= 0.25
        fit = np.zeros(len(pts), bool)
        if e["accepted"]:
            reg = e["registration"]
            tr = np.array(reg["applied_t_ugv_body_uav_body"])
            assert np.array_equal(tr[:3, 3], shift)
            # Keep the same rotation in both placements. Apply the logged map shift only once.
            position = pts @ tr[:3, :3].T + shift
            delta = np.array(reg["navigation_surface_shift_world_m"])
            assert np.isclose(
                np.linalg.norm(delta), float(r["applied_shift_m"]), rtol=0, atol=1e-10
            )
            diff = position @ g[:3, :3].T + g[:3, 3] - world
            before, after = [np.linalg.norm(v, axis=1) for v in (diff, diff + delta)]
            fit = before <= 0.25
            for dist, median, hits, hits10 in (
                (before, "rotated_median_m", "surface_hits", "rotated_hits10"),
                (after, "nav_median_m", "nav_hits", "nav_hits10"),
            ):
                assert abs(float(np.median(dist)) - float(r[median])) < 1e-9
                assert (dist <= 0.25).sum() == int(r[hits]) and (
                    dist <= 0.10
                ).sum() == int(r[hits10])
            errors.append(
                dict(
                    route=r["route"],
                    repeat=r["repeat"],
                    packet=k,
                    wire_sha256=r["wire_sha256"],
                    points=len(pts),
                    before_sum_m=math.fsum(before),
                    after_sum_m=math.fsum(after),
                )
            )
        assert [int(odom.sum()), int(fit.sum())] == [
            int(r["odometry_hits"]),
            int(r["surface_hits"]),
        ]
        if k not in first:
            continue
        act = first[k]
        assert e["accepted"] and act["sha256"] == e["sha256"]
        assert (
            abs(
                (act["control_sim_s"] - air[k]["exposure_ns"] / 1e9)
                - float(r["first_use_s"])
            )
            < 1e-7
        )
        line, length = upcoming(drive["trajectory"], act["control_wall_ns"])
        d = distance(world[:, :2], line)
        row = dict(
            route=r["route"],
            repeat=r["repeat"],
            packet=k,
            wire_sha256=r["wire_sha256"],
            first_control_wall_ns=act["control_wall_ns"],
            future_m=round(length, 6),
        )
        for cm in (50, 100, 200):
            sel = d <= cm / 100
            for tag, mask in [
                ("points", sel),
                ("odometry", sel & odom),
                ("surface", sel & fit),
            ]:
                row[f"{tag}_{cm}cm"] = int(mask.sum())
        rows.append(row)
    return rows, errors


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    assert not sys.flags.optimize
    packet_rows = [p for p in readcsv("packets.csv") if p["group"] == "full_reuse"]
    visits, tracks, places, errors, goals = [], [], [], [], {}
    for r in readcsv("navigation_trials.csv"):
        group, route, rep = r["group"], r["route"], int(r["repeat"])
        if group not in ("ground", "full_reuse"):
            continue
        loc = {
            "ground": ART
            / "2026-12-16_uncertainty_cloud_v1/driving/solo/groups/constrained",
            "full_reuse": ART / "2026-12-25_full_reuse_v1/groups/full_reuse",
        }[group]
        run = loc / "runs" / r["run"]
        score = loc / "scores" / r["run"]
        assert sha(source(score / "outcome.json")) == r["outcome_sha256"]
        drive = data(score / "drive.json")
        result = data(run / "result.json")
        goal = data(run / "goals.json")
        start = drive["first_control_ns"]
        assert start == int(r["first_control_wall_ns"])
        assert drive["goals"] == result["goal_events"] and result["travel_m"][
            "ground"
        ] == float(r["distance_m"])
        if route not in goals:
            goals[route] = dict(
                start=goal["start_world_ned"][:2], targets=goal["goals_world_xy"]
            )
        assert (
            math.dist(goal["start_world_ned"][:2], goals[route]["start"]) < 0.1
            and goal["goals_world_xy"] == goals[route]["targets"]
        )
        assert len(drive["goals"]) == int(r["stops"]) and len(
            goal["goals_world_xy"]
        ) == int(r["required"])
        visit = dict(
            group=group,
            route=route,
            repeat=rep,
            first_control_wall_ns=start,
            stop1_ns="",
            stop2_ns="",
            stop3_ns="",
        )
        for j, g in enumerate(drive["goals"]):
            assert (
                g["goal"] == j
                and math.dist(goal["goals_world_xy"][j], g["position"][:2]) <= 1
            )
            visit[f"stop{j + 1}_ns"] = g["wall_ns"]
        if int(r["finished"]):
            assert drive["goals"][-1]["wall_ns"] == int(r["end_wall_ns"])
        else:
            assert r["status"] == "bounded_run_ended"
        visits.append(visit)
        assert drive["trajectory_columns"] == ["wall_ns", "x_m", "y_m", "goal_index"]
        for stamp, x, y, goal_index in drive["trajectory"]:
            tracks.append(
                dict(
                    group=group,
                    route=route,
                    repeat=rep,
                    elapsed_ms=round((stamp - start) / 1e6),
                    x_m=round(x, 4),
                    y_m=round(y, 4),
                    goal_index=goal_index,
                )
            )
        if group == "full_reuse":
            linked, paired = placement(
                run,
                score,
                drive,
                [
                    p
                    for p in packet_rows
                    if p["route"] == route and int(p["repeat"]) == rep
                ],
            )
            places.extend(linked)
            errors.extend(paired)
    assert (
        len(visits) == 36
        and len(packet_rows) > 0
        and len(places) == sum(bool(p["first_use_s"]) for p in packet_rows)
    )
    config = data(ART / "2026-12-25_full_reuse_v1/groups/full_reuse/config.json")
    for route, site in zip(
        ("Easy", "Moderate", "Difficult"), ("origin", "site_03", "site_05")
    ):
        c = config["routes"][site]
        assert goals[route]["targets"] == [p[:2] for p in c["goals_world_xyz_m"]]
        length = c["mission_contract"]["nominal_polyline_length_m"]
        pts = [[0.0, 0.0]] + c["goal_offsets_body_xy_m"]
        assert abs(length - sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))) < 1e-6
        goals[route]["nominal_m"] = length
    assert {r["wire_sha256"] for r in errors} == {
        p["wire_sha256"] for p in packet_rows if int(p["accepted"])
    }
    savecsv("point_errors.csv", errors)
    savecsv("stop_times.csv", visits)
    savecsv("tracks.csv", tracks)
    savecsv("path_placement.csv", places)
    info = dict(
        goals=goals,
        code_sha256=sha(Path(__file__)),
        versions=dict(
            python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__
        ),
        coordinates="World NED meters. Sampled XY rounded only for printing. Use full-precision XY and wall ns to evaluate distance to the polyline.",
        per_point_sources="Each array is checked against the corresponding sample_source.jsonl body_sha256.",
        point_errors="Per accepted scan, sums of Euclidean distances (m) to exposure-pose reference locations with the same fitted rotation, before and after the logged navigation translation correction.",
        sha256=FILES,
        outputs={
            n: sha(DEST / n)
            for n in (
                "tracks.csv",
                "stop_times.csv",
                "path_placement.csv",
                "point_errors.csv",
            )
        },
    )
    (DEST / "route_sources.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        "drives, track positions, packets, first uses, source files",
        len(visits),
        len(tracks),
        len(packet_rows),
        len(places),
        len(FILES),
    )
    for cm in (50, 100, 200):
        print(
            cm,
            "cm subset, odometry, registration",
            *[
                sum(row[f"{key}_{cm}cm"] for row in places)
                for key in ("points", "odometry", "surface")
            ],
        )


if __name__ == "__main__":
    main()
