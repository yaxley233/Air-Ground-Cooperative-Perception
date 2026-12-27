"""Statistics for the six repeats of each route and matched-query blockage counts."""

from statistics import mean, stdev
import numpy as np

ROUTES = ("Easy", "Moderate", "Difficult")
KEYS = ("no_shift", "equal")


def subset(rows, group):
    return [r for r in rows if r["group"] == group]


def total(rows, key):
    return sum(int(r[key]) for r in rows)


def summarize(rows, routes=ROUTES):
    n = len(rows) // 3
    assert len(rows) == 3 * n and n == 6
    assert {(r["route"], int(r["repeat"])) for r in rows} == {
        (route, i) for route in routes for i in range(1, n + 1)
    }
    by = {}
    for route in (*routes, "All"):
        group = [r for r in rows if route == "All" or r["route"] == route]
        scores = [float(r["scored_s"]) for r in group]
        finishes = [t for t in group if int(t["finished"])]
        by[route] = dict(
            mean=mean(scores),
            sd=stdev(scores),
            finished=len(finishes),
            n=len(scores),
            mean_finish_s=mean(float(r["scored_s"]) for r in finishes)
            if finishes
            else None,
            mean_finish_m=mean(float(r["distance_m"]) for r in finishes)
            if finishes
            else None,
            mean_distance_m=mean(float(r["distance_m"]) for r in group),
        )
    return by


def summarize_placement(rows):
    n = total(rows, "points")
    assert all(int(p["accepted"]) or int(p["surface_hits"]) == 0 for p in rows)
    return dict(
        points=n,
        packets=len(rows),
        rejected=len(rows) - total(rows, "accepted"),
        surface=total(rows, "surface_hits"),
        odometry=total(rows, "odometry_hits"),
    )


def contrast(rows, left, right):
    """Independently resample six repeats within each fixed route and condition."""
    rng = np.random.default_rng(20261225)

    def sample(group):
        lookup = {
            (r["route"], int(r["repeat"])): float(r["scored_s"])
            for r in subset(rows, group)
        }
        a = np.array([[lookup[route, i] for i in range(1, 7)] for route in ROUTES])
        picks = rng.integers(6, size=(20000, 3, 6))
        return a[np.arange(3)[None, :, None], picks].mean(axis=(1, 2))

    diffs = sample(left) - sample(right)
    avg = lambda g: mean(float(t["scored_s"]) for t in subset(rows, g))
    return dict(
        left=left,
        right=right,
        seed=20261225,
        draws=len(diffs),
        delta_s=avg(left) - avg(right),
        interval_s=np.percentile(diffs, [2.5, 97.5]).tolist(),
    )


def totals(rows):
    def add(k):
        return sum(int(r[k]) for r in rows)

    n = add("eligible")
    out = dict(
        queries=len(rows),
        cells=n,
        closed_cells=add("ref_banned"),
        active=add("fresh"),
        reference_path_cells=add("ref_path"),
    )
    for key in KEYS + ("fix_z", "fix_xy"):
        if key + "_blocked" not in rows[0]:
            continue
        c = add(key + "_blocked")
        group = dict(
            blocked=c,
            raw=add(key + "_raw"),
            rate=c / n,
            found=add(key + "_found"),
            affected=sum(int(r[key + "_path_loss"]) > 0 for r in rows),
        )
        if key + "_crossed" in rows[0]:
            group["crossed"] = add(key + "_crossed")
        group["opened"] = add(key + "_opened")
        out[key] = group
    return out


def main():
    """Read the per-drive and paired observations once, including shared runs only once."""
    import argparse
    import csv
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "folder", type=Path, help="Directory with the five full_scan CSV files"
    )
    args = parser.parse_args()

    def read(name):
        with (args.folder / f"{name}.csv").open(newline="") as src:
            return list(csv.DictReader(src))

    rural = read("navigation_trials") + read("adaptations")
    ridge = read("ridge_trials")
    trials = rural + ridge
    if (len(rural), len(ridge)) != (162, 36) or len(
        {r["first_control_wall_ns"] for r in trials}
    ) != 198:
        raise ValueError("Expected 198 distinct drives")
    if any(not int(r["finished"]) and float(r["scored_s"]) != 240 for r in trials):
        raise ValueError("Unexpected noncompletion score")
    print("Scene / condition             Finished   Mean (s)")
    for scene, rows, routes in (
        ("rural", rural, ROUTES),
        ("ridge", ridge, ("slope", "pass", "gully")),
    ):
        for key in sorted({r["group"] for r in rows}):
            group = "full_reuse" if key == "full" else key
            result = summarize(subset(rows, key), routes)["All"]
            print(
                f"{scene:6} {group:22} {result['finished']:2}/{result['n']}     {result['mean']:7.2f}"
            )
    pairs = read("full_bytes")
    if len(pairs) != 34 or not all(
        r["decoded_navigation_fields_equal"] == "True" for r in pairs
    ):
        raise ValueError("Expected 34 matching pairs of decoded scans")
    for variant in ("explicit", "derived"):
        size = total(pairs, f"full_with_{variant}_support_B")
        print(f"{variant} support   {size:,} bytes")
    stats = totals(read("blockage_queries"))
    if stats["queries"] != 60:
        raise ValueError("Expected 60 paired planning queries")
    for variant in KEYS:
        data = stats[variant]
        print(
            f"{variant}   {data['blocked']:,}/{stats['cells']:,} additional blocked cells ({data['rate']:.2%})"
        )


if __name__ == "__main__":
    main()
