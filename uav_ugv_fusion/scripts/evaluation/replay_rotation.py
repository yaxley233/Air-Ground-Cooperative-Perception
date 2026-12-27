"""Place the same recorded points with two rotations and a common reference translation.

Run with the full local logs. This diagnostic changes only placement after the
estimators have returned. It cannot change the logged mapping or driving outcomes.
"""

import os
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys

import numpy as np
import scipy
from scipy.spatial.transform import Rotation

PAPER = Path(os.environ.get("FUSION_ARCHIVE", Path.cwd())).resolve() / "paper"
DEST = Path(os.environ.get("FUSION_RESULTS", Path.cwd() / "outputs")).resolve()

ROOT = PAPER.parent
DATA = PAPER / "evidence/full_scan"
ART = ROOT / "uav_ugv_fusion/artifacts"
RUNS = ART / "2026-12-25_full_reuse_v1"
OUT = DEST
ROWS = {"full_reuse": 1}
INPUTS = {}


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    raw = path.read_bytes()
    INPUTS[path.relative_to(ROOT).as_posix()] = digest(raw)
    return raw


def records(name):
    return list(csv.DictReader(read(DATA / (name + ".csv")).decode().splitlines()))


def frames(run, name, key="frame"):
    records = [
        r
        for r in map(json.loads, read(run / (name + ".jsonl")).splitlines())
        if r.get("bytes", 1)
    ]
    items = {r[key]: r for r in records}
    assert len(items) == len(records), (run, name)
    return items


def replay(trial, packets):
    group = trial["group"]
    stage = RUNS / "groups" / group
    run = stage / "runs" / trial["run"]
    assert (
        digest(read(stage / "scores" / trial["run"] / "outcome.json"))
        == trial["outcome_sha256"]
    )
    receipt = json.loads(read(run / "cloud_receipt.json"))
    assert (
        receipt["arm"] == group
        and receipt["installed"]
        and receipt["fusion"] == "equal"
    )
    assert (
        receipt["shift"]
        and receipt["selector"] == "full_observation"
        and receipt["receiver_derived_support"]
    )
    constraints = json.loads(read(run / "config.json"))["simulation_constraints"]
    seed = constraints["seed"]
    assert (
        seed == 20261120 and constraints["bandwidth"]["bytes_per_second"] == 2_000_000
    )
    aview, gview = (frames(run, name + "_exposures") for name in ("air", "ground"))
    aodom, godom = (
        frames(run, name + "_odometry", "identity") for name in ("Drone1", "Husky1")
    )
    events, samples = (frames(run, name) for name in ("aerial_events", "sample_source"))
    assert len(events) == len(packets) == int(trial["received"])
    assert set(events) == set(samples) == {int(p["packet"]) for p in packets}
    assert sum(e["accepted"] for e in events.values()) == int(trial["accepted"])
    for p in packets:
        k = int(p["packet"])
        e = events[k]
        fit = e["registration"]
        assert (
            e["sha256"] == p["wire_sha256"]
            and fit["method"] == receipt["method"] == p["method"]
        )
        assert int(p["accepted"]) == fit["accepted"] == e["accepted"]
        sample = np.load(
            io.BytesIO(read(run / f"geometry_samples/{k:06d}.npy")), allow_pickle=False
        )
        assert sample.shape == (int(p["points"]), 3) and np.isfinite(sample).all()
        assert digest(sample.tobytes()) == samples[k]["body_sha256"]
        points = sample.astype(float)
        a = np.array(aview[k]["body_pose"])
        g = np.array(gview[k]["body_pose"])
        assert aodom[k]["exposure_ns"] == aview[k]["exposure_ns"]
        assert godom[k]["exposure_ns"] / 1e9 == gview[k]["stamp"]
        for o, name in ((godom[k], "ground"), (aodom[k], "air")):
            assert (
                o["query_ns"]
                == int(p[name + "_query_ns"])
                == o["exposure_ns"] - 20_000_000
            )
        odom = (
            Rotation.from_quat(godom[k]["pose"][3:]).as_matrix().T
            @ Rotation.from_quat(aodom[k]["pose"][3:]).as_matrix()
        )
        measured = np.array(e["relative_position_measurement_m"])
        reference = g[:3, :3].T @ (a[:3, 3] - g[:3, 3])
        # Reconstruct the logged sensor input using only the two exposure poses and the seed.
        rng = np.random.default_rng([seed, 1, k])
        direction = rng.normal(size=3)
        radius = np.cbrt(0.18**3 + rng.random() * (0.20**3 - 0.18**3))
        assert (
            np.max(
                np.abs(
                    measured
                    - reference
                    - radius * direction / np.linalg.norm(direction)
                )
            )
            < 1e-10
        )
        world = points @ a[:3, :3].T + a[:3, 3]

        def errors(rotation, translation):
            predicted = (points @ rotation.T + translation) @ g[:3, :3].T + g[:3, 3]
            return np.linalg.norm(predicted - world, axis=1)

        def score(rotation, expected):
            old = errors(rotation, measured)
            assert int(np.count_nonzero(old <= 0.25)) == int(expected), (
                run,
                k,
                expected,
            )
            exact = errors(rotation, reference)
            # Translation cancels analytically in the ground frame.
            check = np.linalg.norm(
                points @ (rotation - g[:3, :3].T @ a[:3, :3]).T, axis=1
            )
            assert np.max(np.abs(check - exact)) < 1e-9
            return int(np.count_nonzero(exact <= 0.25)), math.fsum(exact)

        ohits, oerr = score(odom, p["odometry_hits"])
        fhits, ferr = "", ""
        if e["accepted"]:
            applied = np.array(fit["applied_t_ugv_body_uav_body"])
            assert np.array_equal(applied[:3, 3], measured)
            fhits, ferr = score(applied[:3, :3], p["surface_hits"])
        else:
            assert int(p["surface_hits"]) == 0
            fhits = 0  # Count the entire scan as misses. There is no fitted distance to average.
        yield dict(
            group=group,
            route=trial["route"],
            repeat=trial["repeat"],
            packet=k,
            wire_sha256=p["wire_sha256"],
            points=len(points),
            accepted=int(e["accepted"]),
            odometry_hits=ohits,
            surface_hits=fhits,
            odometry_sum_m=oerr,
            surface_sum_m=ferr,
        )


def summarize(rows):
    def counts(subset, methods):
        n = sum(r["points"] for r in subset)
        result = dict(scans=len(subset), points=n)
        for method in methods:
            hits = sum(r[method + "_hits"] for r in subset)
            block = dict(hits=hits, fraction=hits / n)
            if all(r[method + "_sum_m"] != "" for r in subset):
                block["mean_cm"] = (
                    100 * math.fsum(r[method + "_sum_m"] for r in subset) / n
                )
            result[method] = block
        return result

    report = {}
    for group in ROWS:
        subset = [r for r in rows if r["group"] == group]
        methods = ["odometry", "surface"]
        report[group] = dict(
            all=counts(subset, methods),
            accepted=counts([r for r in subset if r["accepted"]], methods),
        )
    return report


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    if sys.flags.optimize:
        raise RuntimeError("Run with assertions enabled")
    trials = [r for r in records("navigation_trials") if r["group"] in ROWS]
    packets = records("packets")
    assert len(trials) == 18
    assert {(r["group"], r["route"], r["repeat"]) for r in trials} == {
        (g, s, str(i))
        for g in ROWS
        for s in ("Easy", "Moderate", "Difficult")
        for i in range(1, 7)
    }
    output = []
    for trial in trials:
        inputs = [
            p
            for p in packets
            if all(p[k] == trial[k] for k in ("group", "route", "repeat"))
        ]
        output.extend(replay(trial, inputs))
    assert len(output) == len({r["wire_sha256"] for r in output}) == 556
    models = json.loads(read(DATA / "sources.json"))["models"]
    for name, h in models.items():
        assert digest(read(ROOT / "uav_ugv_fusion/assets" / name)) == h
    freeze = json.loads(read(RUNS / "freeze.json"))
    versions = json.loads(read(DATA / "sources.json"))["versions"]
    for name, h in versions.items():
        assert digest(read(ROOT / name)) == h == freeze["files"][str(ROOT / name)]
    raw = io.StringIO()
    writer = csv.DictWriter(raw, fieldnames=list(output[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(output)
    table = raw.getvalue().encode()
    manifest = (json.dumps(INPUTS, sort_keys=True, indent=2) + "\n").encode()
    report = dict(
        groups=summarize(output),
        rows=ROWS,
        trials=len(trials),
        scans=len(output),
        tolerance_m=0.25,
        seed=20261120,
        query_offset_ms=-20,
        version=dict(
            head=freeze["head"],
            python=sys.version.split()[0],
            numpy=np.__version__,
            scipy=scipy.__version__,
            code=versions,
            models=models,
        ),
        inputs=len(INPUTS),
        inputs_sha256=digest(manifest),
        table_sha256=digest(table),
        script_sha256=digest(Path(__file__).read_bytes()),
    )
    OUT.mkdir(exist_ok=True)
    (OUT / "rotation_inputs.json").write_bytes(manifest)
    (OUT / "rotation_reference.csv").write_bytes(table)
    (OUT / "rotation_reference.json").write_text(
        json.dumps(report, sort_keys=True, indent=2) + "\n"
    )
    print(json.dumps(report["groups"], indent=2))


if __name__ == "__main__":
    main()
