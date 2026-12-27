"""Resolve a paper condition or start one independent simulation in a fresh process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
LIBRARY = ROOT / "runtime/navigation/libcloud_reuse.so"
FULL = {
    "full_reuse",
    "communication",
    "spatial",
    "odometry",
    "combined",
    "unconstrained",
}
ODOMETRY = {"odometry", "combined"}
EXPLICIT = {"communication", "combined"}
PORTS = {"voi", "where2comm"}
CORRECT = {"full_reuse", "communication", "unconstrained"} | PORTS
GROUPS = {
    "rural": FULL | PORTS | {"ground"},
    "ridge": {"ground", "full_reuse"},
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selection(group, route):
    solo = group == "ground"
    return dict(
        route=route,
        mode="ground" if solo else "cooperative",
        profile="field",
        assistance="periodic" if solo else "aircraft",
    )


def configuration(scene, group):
    """Reconstruct the field profile. The full-scan selector is bound separately."""
    if group not in GROUPS[scene]:
        raise ValueError(f"No {group} drives in {scene}")
    doc = read(CONFIGS / "woodland.json")
    if scene == "ridge":
        ridge = read(CONFIGS / "ridge_forest.json")
        doc["routes"] = ridge["routes"]
        doc["navigation"]["scene_map"] = ridge["scene_map"]
        doc["default_selection"]["route"] = "slope"
    mode = doc["modes"]["cooperative"]
    mode["registration_runtime"]["receiver_derived_support"] = group not in EXPLICIT
    if group == "unconstrained":
        alternative = read(CONFIGS / "unconstrained.json")
        mode["simulation_constraints"] = alternative["simulation_constraints"]
        doc["navigation"]["scout"]["ignore_byte_budget"] = alternative[
            "ignore_byte_budget"
        ]
    return doc


def describe(doc, group, route):
    from uav_ugv_fusion.navigation_profile import resolve_profile
    from uav_ugv_fusion.cooperation_constraints import validate_constraints

    selected = selection(group, route)
    cfg, _, _ = resolve_profile(doc, ROOT, ROOT / "outputs", **selected)
    validate_constraints(cfg)
    if group == "ground":
        return dict(route=route, mode="ground", aerial_cloud=False)
    settings = cfg["simulation_constraints"]
    bandwidth = settings["bandwidth"]
    return dict(
        route=route,
        mode="cooperative",
        selector="full" if group in FULL else group,
        extra_features=group in EXPLICIT,
        rotation="odometry" if group in ODOMETRY else "surface",
        translation_correction=group in CORRECT,
        link_Bps=bandwidth["bytes_per_second"] if bandwidth["enabled"] else None,
        odometry_offset_ms=-20 if settings["clock_sync"]["enabled"] else 0,
    )


def bind(doc, group, out):
    """Install exactly one set of experiment hooks in a fresh interpreter."""
    import protocol
    from uav_ugv_fusion import (
        cooperation_constraints as sensor,
        escort_online as online,
    )
    from uav_ugv_fusion.airborne_assistance import AirborneAssistance
    from escort_perception import Perception

    settings = doc["modes"]["cooperative"]["simulation_constraints"]
    install = (
        protocol.install_delayed
        if settings["clock_sync"]["enabled"]
        else protocol.install_exact
    )
    install(online, sensor, settings, out)
    prediction = protocol.use_local_gravity(Perception)
    if group in FULL:
        AirborneAssistance.select = protocol.full_observation
    if group in ODOMETRY:
        protocol.direct_odometry(online, Perception, out)
    protocol.observe_inputs(online, Perception, out)
    measured = online.receive_observation
    mode = (
        "solo" if group == "ground" else ("equal" if group in CORRECT else "no_shift")
    )
    protocol.install_receiver(online, mode, LIBRARY)
    if group in ODOMETRY:
        # This transform has no fitted residual to apply.
        online.receive_observation = measured
    if group in PORTS:
        from table2_baselines import adapter

        adapter.install(online, Perception, out, group)
    return prediction


def launch(doc, scene, group, route, out):
    """Each invocation creates an independent run, leaving the input scene untouched."""
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled")
    if out.exists():
        raise FileExistsError(out)
    if Path.cwd() != ROOT:
        raise RuntimeError("Run from the uav_ugv_fusion directory")
    from teleop import live_labels
    import run_escort_navigation as runner

    baseline = Path(os.environ.get("FUSION_BASELINE_ROOT", ROOT)).resolve()
    native = doc["navigation"]["native_scan_runtime"]
    engine = (ROOT / native["project"]).resolve()
    if not engine.is_relative_to(ROOT / "runtime/engine"):
        raise ValueError("Use an isolated, writable simulation project")
    for item in (
        engine,
        ROOT / native["library"],
        LIBRARY,
        baseline
        / "artifacts/scene_labels/inspection/Binaries/Linux/libUnrealEditor-RuntimeLabelExport.so",
    ):
        if not item.is_file():
            raise FileNotFoundError(item)
    live_labels.ROOT = baseline
    (ROOT / "artifacts").mkdir(exist_ok=True)
    params = describe(doc, group, route)
    with TemporaryDirectory() as temp:
        rules = CONFIGS / "render_label_rules.json"
        if scene == "ridge":
            # Keep the Rural Australia label contract, changing only the UE map.
            private = Path(temp) / rules.name
            private.write_text(
                json.dumps(dict(read(rules), map=doc["navigation"]["scene_map"]))
            )

            def context(host, file, name):
                assert Path(file) == rules and name == doc["navigation"]["scene_map"]
                return live_labels.context(host, private, name)

            runner.context = context
        config = Path(temp) / "profile.json"
        config.write_text(json.dumps(doc, indent=2) + "\n")
        sys.argv = [
            str(Path(__file__).resolve()),
            "--config",
            str(config),
            "--launch",
            "--output",
            str(out),
        ]
        for key, value in selection(group, route).items():
            sys.argv.extend(["--" + key, value])
        prediction = bind(doc, group, out)
        try:
            runner.main()
        finally:
            if out.is_dir():
                runner.save(out / "profile.json", doc)
                runner.save(
                    out / "cloud_receipt.json",
                    dict(
                        arm=group,
                        scene=scene,
                        config=sha(config),
                        installed=True,
                        program=sha(__file__),
                        library=sha(LIBRARY),
                        predict=prediction,
                        fusion="equal",
                        full=group in FULL,
                        shift=group in CORRECT,
                        receiver_derived_support=group not in EXPLICIT,
                        selector="full_observation" if group in FULL else group,
                        settings=params,
                    ),
                )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scene", choices=GROUPS, default="rural")
    p.add_argument("--group", choices=sorted(GROUPS["rural"]), default="full_reuse")
    p.add_argument("--route", help="Defaults to the first route of the selected scene")
    p.add_argument(
        "--launch",
        action="store_true",
        help="Start the simulator using the external assets",
    )
    p.add_argument("--output", type=Path, help="A new directory for this drive")
    args = p.parse_args()
    if args.group not in GROUPS[args.scene]:
        p.error("This combination was not evaluated")
    doc = configuration(args.scene, args.group)
    route = args.route or doc["default_selection"]["route"]
    if route not in doc["routes"]:
        p.error("Choose a route from " + ", ".join(doc["routes"]))
    if args.launch != bool(args.output):
        p.error("Use --launch and --output together for a new drive")
    if args.launch:
        launch(doc, args.scene, args.group, route, args.output.resolve())
    else:
        print(json.dumps(describe(doc, args.group, route), indent=2))


if __name__ == "__main__":
    main()
