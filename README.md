# Air–Ground Cooperative Perception of Off-Road Traversability for GNSS-Denied Environments without Prior Maps

[Videos](#simulation-videos) · [Woodlands](#simulated-woodlands) · [Results](#driving-results) · [Fixed inputs](#fixed-input-comparisons) · [Quick start](#quick-start) · [Experiments](#experiment-guide) · [Code](#code-map) · [Reproduction](#reproduction)

A tree can hide a bend in a dirt track from a ground robot. A drone can see the bend from above. To locate it relative to the ground robot's wheels without satellite positioning or a prior map, we use **one aerial semantic point cloud for both registration and traversability mapping**.

[![The two robots pair independent camera and LiDAR observations by scan ID. The ground robot aligns a shared rock, maps terrain behind it and plans a path around it.](uav_ugv_fusion/figures/system_overview.png)](uav_ugv_fusion/figures/system_overview.png?raw=true)

**[Fig. 2 · Full size](uav_ugv_fusion/figures/system_overview.png?raw=true)** Both robots see the bracketed rock. The ground robot derives surface normals from the received points, estimates the relative rotation and corrects the measured displacement. It maps the terrain behind the rock in 0.25 m cells. The blue path skirts the rock.

Across six simulated woodland routes, the ground robot completed **31/36 drives alone** and **36/36 with aerial support** over a shared **2 MB/s** link. The simulator supplied local motion and a noisy displacement between the two exposures.

<details>
<summary>中文简介</summary>

树根挡住了地面车前方的弯道。无人机能看到弯道，地面车还需要知道它相对车轮的位置。两端独立曝光，无人机发送完整的语义点云。地面车用两端都能看见的岩石、树干等表面估计相对旋转，修正测得的相对平移，再用同一份点云把遮挡后的地面加入通行代价图。

仿真提供局部运动和带误差的相对位移。两端共用 2 MB/s 的双向链路。在两处林地的六条路线上，单车完成 31/36 趟，空地协同完成 36/36 趟。未完成按 240 秒计，Rural Australia 与 RidgeForest 的平均计分用时分别缩短 48.55% 和 44.05%。前者主要减少了绕行，后者的差异主要来自单车在同一棵树上的三次碰撞。

</details>

## Simulation videos

<p align="center">
  <a href="uav_ugv_fusion/videos/easy_cooperative.mp4?raw=true"><img src="uav_ugv_fusion/videos/navigation.gif" width="672" alt="The drone and ground robot turn near a fallen tree, with synchronized overview, onboard and aerial views."></a>
</p>

| Rural Australia | Ground only | Air–ground |
|---|---:|---:|
| Easy | [MP4 · 17.2 MB](uav_ugv_fusion/videos/easy_ground.mp4?raw=true) | [MP4 · 17.8 MB](uav_ugv_fusion/videos/easy_cooperative.mp4?raw=true) |
| Moderate | [MP4 · 36.5 MB](uav_ugv_fusion/videos/moderate_ground.mp4?raw=true) | [MP4 · 25.4 MB](uav_ugv_fusion/videos/moderate_cooperative.mp4?raw=true) |
| Difficult | [MP4 · 43.8 MB](uav_ugv_fusion/videos/difficult_ground.mp4?raw=true) | [MP4 · 31.2 MB](uav_ugv_fusion/videos/difficult_cooperative.mp4?raw=true) |

## Simulated woodlands

**Rural Australia** is an Unreal Engine environment by Andrew Svanberg Hamilton. The pack uses photogrammetry to recreate Australian trees, rocks and terrain. We trained the perception models in this woodland and tested three routes in Unreal Engine 5.2.

[Download Rural Australia on Fab](https://fab.com/s/a6b34008be90) · [Setup](#reproduction)

<p align="center">
  <a href="uav_ugv_fusion/figures/woodland_views.png?raw=true"><img src="uav_ugv_fusion/figures/woodland_views.png" width="510" alt="A simulated drone above a ground vehicle. The ground camera sees tree roots blocking the track, while the aerial view reveals its bend."></a>
</p>

**[Fig. 1 · Full size](uav_ugv_fusion/figures/woodland_views.png?raw=true)** The orange brackets mark the same roots in both views. The unmanned ground vehicle (UGV) cannot see where the track goes. The unmanned aerial vehicle (UAV) sees it bend along the dashed line.

For **RidgeForest**, we built a [different terrain and obstacle layout](uav_ugv_fusion/simulator/ridge_forest/layout.py) using the same assets, vehicles and physics. No training or validation position falls inside it. We kept the classifiers and navigation settings fixed.

<details>
<summary>Sensors and input errors · Table I</summary>

The UGV starts each drive with an ordered list of stops and an empty map. It uses camera-visible returns from a forward-facing 32-channel LiDAR (90°, 50 m). The UAV uses a 128-channel LiDAR (360°, 80 m). The simulator provides each robot's local motion, the UGV pose at exposure and the relative displacement between exposures.

| Input | Constrained | Unconstrained reference |
|---|---:|---:|
| Shared link, both directions combined | 2 MB/s | Unlimited |
| Attitude and gravity query relative to each exposure | −20 ms | 0 ms |
| UAV clock offset for escort messages | −5 to −3 ms | 0 ms |
| Relative translation error | 0.18–0.20 m | 0 m |

In both settings, the cameras trigger independently. The proposed method and the unconstrained reference both estimate rotation by matching surfaces and apply a translation correction bounded by 0.20 m.

We trained the classifiers on 791 frame pairs from three recordings. On 233 pairs from a fourth recording, accuracy on labeled returns reached 81.21% for the UGV and 78.67% for the UAV. In Rural Australia, 17 training positions lie within 1 m of a recorded UGV position on Easy. None do on Moderate or Difficult.

</details>

## Driving results

Each method ran six times on each of three fixed routes per scene, with a fresh simulator start for every drive. We timed each drive from the first UGV command to the final stop. The UGV had to come within 1 m of each stop in order, measured horizontally, with no dwell time. A timeout, disallowed collision or horizontal separation over 8 m scored **240 s**.

| Scene | Ground only | Proposed at 2 MB/s |
|---|---:|---:|
| Rural Australia | 134.13 s (16/18) | **69.01 s (18/18)** |
| RidgeForest | 74.52 s (15/18) | **41.69 s (18/18)** |

Mean scored time fell by **48.55% in Rural Australia** and **44.05% in RidgeForest**. We computed these reductions from the unrounded Table II means over all 18 starts per method and scene. Parentheses show completions over attempts.

[![Rural Australia routes from the paper. Blue ground-only tracks detour before the first stop on Moderate and after it on Difficult. Red dashed tracks show the cooperative drives.](uav_ugv_fusion/figures/route_trials.png)](uav_ugv_fusion/figures/route_trials.png?raw=true)

**[Fig. 4 · Full size](uav_ugv_fusion/figures/route_trials.png?raw=true)** These tracks show six drives per method on each Rural Australia route. On Moderate, the first stop was 13.5 m from the start. One solo drive covered 122 m without reaching it. On Difficult, the solo timeout came between stops 1 and 2. The distances above each panel sum the straight segments from the start through the stops. Track projections are approximate on slopes.

In **RidgeForest**, three ground-only collisions at the same tree on Gully account for 31.59 s of the 32.83 s mean saving. The cause of the collisions remains unclear. Across Slope and Pass alone, the ground robot was 1.23 s faster on average.

## Fixed-input comparisons

We replayed the same Rural Australia observations within each comparison to measure changes in communication, point placement and the map.

[![Paired tests of bandwidth, timing and translation. Removing extra features saves bytes, surface fitting improves point placement, and translation correction reduces extra blockage.](uav_ugv_fusion/figures/constraint_methods.png)](uav_ugv_fusion/figures/constraint_methods.png?raw=true)

**[Fig. 3 · Full size](uav_ugv_fusion/figures/constraint_methods.png?raw=true)** The point clouds and height profiles are schematic. Red cells mark observed ground that is open with the simulator's exact displacement but blocked on the test map.

- **[Bandwidth](uav_ugv_fusion/scripts/evaluation/packets.py).** Encoding the same 34 full scans without separate registration features reduced traffic from 99.90 MB to 60.86 MB (39.1%). The decoded coordinates and class probabilities matched in every pair.
- **[Timing and rotation](uav_ugv_fusion/scripts/evaluation/replay_rotation.py).** We held the measured translation fixed for 556 scans. Of 283,300 sampled points, 70.47% fell within 0.25 m of their reference positions with odometry and 98.32% with surface fitting. Points from three rejected scans count as misses for surface fitting.
- **[Translation](uav_ugv_fusion/scripts/evaluation/replay_blockage.py).** Across 60 planning queries, the correction reduced extra blockage from 55,870 to 3,340 of 752,265 eligible cell observations (7.43% to 0.44%). A cell can recur in successive queries. This comparison measures sensitivity to displacement error and cannot establish physical safety.

## Quick start

Use Linux, Python 3.12 with venv support, and the Zstandard shared library (`libzstd.so.1`). From the repository root, inspect a paper condition without starting Unreal Engine.

```bash
cd uav_ugv_fusion
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
bash scripts/offroad_python.sh scripts/drive.py --scene rural --group full_reuse --route origin
```

The JSON should show `"selector": "full"`, `"rotation": "surface"`, `"translation_correction": true` and `"link_Bps": 2000000`.

### Align two scans on CPU

Paste this into the same shell. Three synthetic planes stand in for overlapping LiDAR surfaces. We add a 19 cm error to the measured displacement and let the receiver estimate the correction. This example needs no recordings, checkpoints or GPU.

```bash
bash scripts/offroad_python.sh - <<'PY'
import numpy as np
from uav_ugv_fusion.surface_rotation import register_surface_rotation
from uav_ugv_fusion.cloud_prior import surface_shift

rng = np.random.default_rng(42)
xyz = rng.uniform([-3, -4, -1], [5, 6, 3], size=(6000, 3))
for axis, value in enumerate([4, -3, 2]):
    xyz[axis::3, axis] = value

down = np.array([0., 0., 1.])
offset = np.array([1., 0., -2.])
measured = offset + [0.19, 0., 0.]
fit, _ = register_surface_rotation(xyz + offset, down, xyz, down, measured, 0.20)
assert fit["accepted"]
correction = surface_shift(fit, np.eye(4), 0.20)
print("Correction in metres", correction.round(3))
np.testing.assert_allclose(correction, [-0.19, 0, 0], atol=0.002)
PY
```

Expect a correction near `[-0.190, 0.000, 0.000]` m. The 20 cm bound limits how far a scan can move. The synthetic input illustrates the sign and scale of the correction.

## Experiment guide

[`drive.py`](uav_ugv_fusion/scripts/drive.py) resolves the route and group. [`protocol.py`](uav_ugv_fusion/scripts/protocol.py) applies the exposure timing, scan selection and receiver settings. Run each condition in a fresh process.

- `--scene rural` accepts `--route origin`, `site_03` or `site_05` for Easy, Moderate or Difficult, respectively.
- `--scene ridge` accepts `--route slope`, `pass` or `gully` with `--group ground` or `full_reuse`.

### Navigation methods · Table II

The following groups cover Rural Australia. Both adapted methods use the same registration and UGV controller as our method. The reference removes the link limit and injected errors while keeping independent exposures and surface registration.

| `--group` | Method | Mean time | Finished |
|---|---|---:|---:|
| `ground` | Ground only | 134.13 s | 16/18 |
| `voi` | [Path VoI](https://arxiv.org/abs/2512.06207) (adapted) | 79.49 s | 18/18 |
| `where2comm` | [Where2comm](https://github.com/MediaBrain-SJTU/Where2comm/tree/d3432523973b8c11df71e8e85750b2cb6fbe9dbb) (adapted) | 84.26 s | 18/18 |
| `full_reuse` | Proposed | 69.01 s | 18/18 |
| `unconstrained` | Unconstrained reference | 67.12 s | 18/18 |

### Full-scan ablations · Table III

Each group sends full scans in Rural Australia under the same bandwidth, timing and translation constraints. The second row sends separate registration features even though the UGV still derives its own normals.

| `--group` | Extra features | Rotation | Translation | Mean time | Finished |
|---|---|---|---|---:|---:|
| `full_reuse` | No | Surface fit | Corrected | 69.01 s | 18/18 |
| `communication` | Yes | Surface fit | Corrected | 92.94 s | 18/18 |
| `spatial` | No | Surface fit | Measured | 116.38 s | 16/18 |
| `odometry` | No | Odometry | Measured | 121.11 s | 17/18 |
| `combined` | Yes | Odometry | Measured | 139.29 s | 17/18 |

Table II includes 126 drives across both scenes. Table III includes 90, sharing the 18 Rural Australia `full_reuse` drives with Table II. This gives **198 distinct scored drives**. Two interrupted attempts were repeated with the same starts and goals. Some methods ran in separate batches.

## Code map

| Start here | What to inspect |
|---|---|
| [Configs](uav_ugv_fusion/configs) | [Common profile](uav_ugv_fusion/configs/woodland.json), [RidgeForest routes](uav_ugv_fusion/configs/ridge_forest.json), sensor settings and association rules |
| [Perception](uav_ugv_fusion/scripts/perception) | [Camera and LiDAR input preparation](uav_ugv_fusion/scripts/perception/prepare_spatial_inputs_v2.py), [point classification](uav_ugv_fusion/scripts/perception/run_fullpoint_semantics.py) and ground model adaptation |
| [Registration](uav_ugv_fusion/src/uav_ugv_fusion/surface_rotation.py) | [Packet layout](uav_ugv_fusion/src/uav_ugv_fusion/ground_registration.py), surface fitting and [bounded correction](uav_ugv_fusion/src/uav_ugv_fusion/cloud_prior.py) |
| [Navigation](uav_ugv_fusion/scripts/navigation) | [Ground and aerial fusion](uav_ugv_fusion/src/uav_ugv_fusion/cloud_reuse.py), [cost map and planning](uav_ugv_fusion/src/uav_ugv_fusion/escort_navigation.py) and [communication baselines](uav_ugv_fusion/scripts/table2_baselines) |
| [Simulator](uav_ugv_fusion/simulator) | Native sensors, [RidgeForest layout](uav_ugv_fusion/simulator/ridge_forest/layout.py) and [capture utilities](uav_ugv_fusion/scripts/capture) |
| [Evaluation](uav_ugv_fusion/scripts/evaluation) | [Drive statistics](uav_ugv_fusion/scripts/evaluation/metrics.py), [validation pair](uav_ugv_fusion/scripts/evaluation/replay_pair.py), recorded trajectories and map comparisons |

## Reproduction

The quick start runs from this checkout. The following workflows require external inputs. Recordings, experiment logs, learned weights, Unreal projects, licensed scene assets and compiled plugins are excluded from this source release.

<details>
<summary>Replay recorded observations or recompute the tables</summary>

Continue in `uav_ugv_fusion` with the virtual environment active. The native map and planner libraries need a C++17 compiler with OpenMP. Run the commands corresponding to the inputs you have.

```bash
python -m pip install -e '.[simulation]'
bash scripts/build_native.sh
```

| Environment variable | Required contents |
|---|---|
| `FUSION_ARCHIVE` | Root of the original archive containing `paper/evidence/full_scan/` and `uav_ugv_fusion/artifacts/`. Keep the original paths in the recorded manifests valid. |
| `FUSION_ASSETS` | Asset root containing `trajectory/dataset/recordings/`, `spatial_pipeline/e2e/features/`, `fullpoint/` and `semantic_navigation/current_v2/`. |
| `FUSION_RESULTS` | A new writable directory for generated tables and maps. Defaults to `outputs/`. |

With the five score tables (`navigation_trials.csv`, `adaptations.csv`, `ridge_trials.csv`, `full_bytes.csv` and `blockage_queries.csv`) only the first command is needed. Rebuilding the remaining outputs requires the corresponding raw inputs.

```bash
bash scripts/offroad_python.sh scripts/evaluation/metrics.py "$FUSION_ARCHIVE/paper/evidence/full_scan"
bash scripts/offroad_python.sh scripts/evaluation/replay_routes.py
bash scripts/offroad_python.sh scripts/evaluation/replay_rotation.py
bash scripts/offroad_python.sh scripts/evaluation/replay_blockage.py --workers 3
bash scripts/offroad_python.sh scripts/evaluation/replay_pair.py
bash scripts/offroad_python.sh scripts/evaluation/collect_semantics.py
```

The Figure 2 replay checks the transmitted packet, four map categories and all 47 path nodes. It also reports whether every floating-point cost matches the archived digest. Costs can vary between builds and runs. The blockage replay checks the native library digest and exact sample locations. A different compiler or numerical environment can fail these checks. The reference replay used Python 3.12.13, NumPy 2.5.2, SciPy 1.18.0 and PyTorch 2.11.0. Keep Python assertions enabled.

</details>

<details>
<summary>Run a new simulated drive and make a review video</summary>

Use the simulation dependencies and native libraries above, CUDA, Unreal Engine 5.2.1 on Linux and an isolated, writable AirSim project. The launcher expects `runtime/engine/Inspection.uproject` and the matching sensor plugin specified by [the profile](uav_ugv_fusion/configs/woodland.json). Set `FUSION_BASELINE_ROOT` to the original recording workspace containing the protected sources and inspection binaries listed in the [recording manifest](uav_ugv_fusion/configs/recording_semantic_baseline_v19_20261117.json). The launcher verifies their hashes before driving.

Place the two semantic heads in `assets/semantic_navigation/current_v2/heads/full/`. Use the [DINOv3 revision](https://github.com/facebookresearch/dinov3/tree/adc254450203739c8149213a7a69d8d905b4fcfa) and ViT-B/16 weights named in [the perception config](uav_ugv_fusion/configs/fullpoint/config.json). For the `where2comm` condition only, `bash scripts/offroad_python.sh scripts/table2_baselines/reference.py` downloads and verifies two pinned upstream files.

Choose an unused output directory and ensure ports 41451 and 41452 are free. Without `--launch` and `--output` the command only prints settings.

```bash
bash scripts/offroad_python.sh scripts/drive.py --scene ridge --group full_reuse \
    --route gully --launch --output outputs/ridge_gully_r1
```

For runs with overview footage, a driver view and navigation traces, [the review renderer](uav_ugv_fusion/scripts/make_navigation_review.py) aligns the two camera views with the cost map, path and goal used for control. With FFmpeg and Noto Sans CJK installed, it writes `navigation_review.mp4`.

</details>

## License

Copyright © 2025 [Li Minjian](https://github.com/yaxley233).

Project code is available under the [MIT License](LICENSE). Third-party software, weights and scene assets retain their respective terms.
