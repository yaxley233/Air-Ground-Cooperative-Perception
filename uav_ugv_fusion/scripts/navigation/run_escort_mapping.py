#!/usr/bin/env python3
"""Full-return semantic map evaluation; no post-registration point budget."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import run_fullpoint_semantics as full
import run_resampled_full_pipeline as base
from prepare_spatial_inputs_v2 import load_pair
from uav_ugv_fusion.geometry import transform_points
from uav_ugv_fusion.recording import sha256_file, snapshot_camera
from uav_ugv_fusion.lidar_projection import ue_body_world_ned
from uav_ugv_fusion.spatial_inputs import native_geometry
from uav_ugv_fusion.surface_batch import BatchSurfaceReceiver
from uav_ugv_fusion.understory_inputs import lower_surface

save, load, read = base.save, base.load, base.read


def aligned(snapshot, keys):
    """Map reduction for queries only; every point already entered the map."""
    k, inv, n = np.unique(snapshot['keys'], axis=0, return_inverse=True, return_counts=True)
    p = np.zeros((len(k), 24))
    np.add.at(p, inv, snapshot['probability'])
    p /= n[:, None]
    codes, query = base.packed(k), base.packed(keys)
    ids = np.searchsorted(codes, query)
    found = ids < len(k)
    found[found] &= codes[ids[found]] == query[found]
    result = np.zeros((len(keys), 24))
    result[found] = p[ids[found]]
    return result, found


def reference(geometry, targets):
    xyz = np.concatenate([geometry[s]['world'] for s in ['ugv', 'uav']])
    keys, inv = np.unique(np.floor(xyz/.2).astype(np.int64), axis=0, return_inverse=True)
    votes = np.zeros((len(keys), 24), np.int32)
    for s, idx in [('ugv', inv[:len(targets['ugv'])]), ('uav', inv[len(targets['ugv']):])]:
        np.add.at(votes, (idx, targets[s]), 1)
    votes[:, 0] = 0
    truth = votes.argmax(1).astype(np.uint8)
    truth[(votes > 0).sum(1) != 1] = 0
    seen_g = np.zeros(len(keys), bool)
    seen_g[inv[:len(targets['ugv'])]] = True
    seen_u_label = np.zeros(len(keys), bool)
    seen_u_label[inv[len(targets['ugv']):][targets['uav'] > 0]] = True
    return keys, truth, seen_u_label & ~seen_g & (truth > 0)


def metrics(truth, prediction, mask):
    return base.summary(base.cm(truth, prediction, mask & (truth > 0)))


def brief(m):
    return {k: v for k, v in m.items() if k not in ['confusion', 'per_class']}


def figure(out, snapshots, center, frame):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    colors = plt.get_cmap('tab20')(np.arange(24) % 20)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True)
    shown = {}
    for ax, (name, snap) in zip(axes, snapshots.items()):
        xyz = snap['points_world'] - center
        hag, supported = lower_surface(xyz)
        keep = (np.linalg.norm(xyz[:, :2], axis=1) <= 20) & supported & (hag >= -.35) & (hag <= 3)
        idx = np.flatnonzero(keep)
        # This limit is purely a picture rendering budget, never a map input.
        if len(idx) > 40000:
            idx = idx[np.linspace(0, len(idx)-1, 40000).astype(int)]
        ax.scatter(xyz[idx, 0], xyz[idx, 1], c=snap['probability'][idx].argmax(1),
                   s=1, cmap=ListedColormap(colors), vmin=0, vmax=23, rasterized=True)
        ax.scatter(0, 0, marker='^', c='black', s=45)
        ax.set(xlim=(-20, 20), ylim=(-20, 20), aspect='equal', xlabel='World X offset (m)', ylabel='World Y offset (m)',
               title=f'{name}\n{len(snap["points_world"]):,} stored surfaces')
        shown[name] = dict(stored=len(xyz), low_within20m=int(keep.sum()), displayed=len(idx))
    fig.suptitle(f'Full-point map, frame {frame}; estimated 0–3 m layer; class colours shared')
    (out/'figures').mkdir(exist_ok=True)
    fig.savefig(out/'figures'/f'map_{frame}.png', dpi=160)
    plt.close(fig)
    return shown


def offline(c, out):
    import torch
    torch = base.initialize(c)
    semroot = Path(c['semantic_root'])
    semcfg = load(c['semantic_config'])
    rr = [r for r in load(semroot/'prepared.json')['rows'] if r['split'] == 'validation']
    pairs = [r for r in rr if r['source'] == 'ugv']
    by = {r['pair_id']+'/'+r['source']: r for r in rr}
    registrations = {r['pair_id']: r for r in load(c['registrations'])}
    models = {s: full.model(semcfg, semroot, 'full', s) for s in ['ugv', 'uav']}
    maps = {s: BatchSurfaceReceiver(c['surface_library'], c['map_capacity']) for s in ['UGV only', 'RoMa cooperative', 'GT same availability']}
    sums = {mode: {subset: np.zeros((24, 24), np.int64) for subset in ['all', 'low3m', 'geometric_blind', 'semantic_demand']}
            for mode in maps}
    per, timings, changes, events, placements, figures = [], [], [], [], [], {}
    provenance = {str(Path(c['registrations']).resolve()): sha256_file(c['registrations'])}
    for source in ['ugv', 'uav']:
        p = semroot/'heads/full'/f'{source}.pt'
        provenance[str(p.resolve())] = sha256_file(p)
    with (out/'progress.jsonl').open('x') as progress:
        for i, row in enumerate(pairs):
            start = time.perf_counter()
            packet, calib, cameras, body, _ = load_pair(Path(semcfg['raw'])/row['session'], row['frame'])
            now, rec = row['time'], registrations[row['pair_id']]
            geom, probs, truth, poses = {}, {}, {}, {}
            timing = dict(frame=row['frame'])
            for source in ['ugv', 'uav']:
                tick = time.perf_counter()
                r = by[row['pair_id']+'/'+source]
                a = read(r['full_input'])
                geo = native_geometry(packet[r['agent']], cameras[r['agent']], calib['local_ned_origins_ue_cm'][r['agent']], body,
                                      width=752, height=480)
                assert np.array_equal(a['ray_index'], geo['ray_index'])
                tc, _ = snapshot_camera(cameras[r['agent']])
                tb = ue_body_world_ned(cameras[r['agent']])
                poses[source] = tb
                geom[source] = dict(body=transform_points(geo['points_camera'], np.linalg.inv(tb)@tc),
                                    world=transform_points(geo['points_camera'], tc))
                patch_path = full.feature_path(semcfg, r)
                patch = read(patch_path)['patch']
                timing[source+'_load_geometry_ms'] = (time.perf_counter()-tick)*1000
                tick = time.perf_counter()
                with torch.inference_mode():
                    probability = models[source](*full.frame_args(a, patch)).softmax(1)
                    assert torch.isfinite(probability).all()
                    probs[source] = probability.cpu().numpy()
                torch.cuda.synchronize()
                timing[source+'_cached_feature_head_export_ms'] = (time.perf_counter()-tick)*1000
                # Labels are loaded after predictions, and never passed into the model or receiver.
                target_path = semroot/'targets'/(base.stem(r, source)+'.npz')
                y = read(target_path)
                assert np.array_equal(y['ray_index'], a['ray_index'])
                truth[source] = y['labels_3d']
                for p in [Path(r['full_input']), patch_path, target_path]:
                    provenance[str(p.resolve())] = sha256_file(p)
            estimated = poses['ugv']@np.asarray(rec['candidate_t_ugv_body_uav_body']) if rec['accepted'] else None
            tick = time.perf_counter()
            placed = transform_points(geom['uav']['body'], estimated) if rec['accepted'] else geom['uav']['body']
            timing['uav_transform_ms'] = (time.perf_counter()-tick)*1000
            if rec['accepted']:
                error = np.linalg.norm(placed-geom['uav']['world'], axis=1)
                placements.append(dict(frame=row['frame'], points=len(error), over_0_1m=int((error > .1).sum()),
                                       median_m=float(np.median(error)), p95_m=float(np.quantile(error, .95))))
            snapshots = {}
            for mode, receiver in maps.items():
                tick = time.perf_counter()
                for j, source in enumerate(['ugv', 'uav']):
                    registered = j == 0 or (mode != 'UGV only' and rec['accepted'])
                    xyz = placed if j == 1 and mode == 'RoMa cooperative' else geom[source]['world']
                    event = receiver.ingest(xyz, probs[source], j, i, now, registered=registered)
                    assert event['points'] == len(truth[source])
                    events.append(dict(frame=row['frame'], mode=mode, source=source, **event))
                timing[mode+'_ingest_ms'] = (time.perf_counter()-tick)*1000
                tick = time.perf_counter()
                if i == 0 or row['frame'] in c['figure_frames']:
                    snapshots[mode] = receiver.snapshot(now)
                timing[mode+'_snapshot_ms'] = (time.perf_counter()-tick)*1000
            if i == 0:
                old = BatchSurfaceReceiver(c['previous_surface_library'])
                old.ingest(geom['ugv']['world'], probs['ugv'], 0, i, now)
                old.ingest(placed, probs['uav'], 1, i, now, registered=rec['accepted'])
                old_snap = old.snapshot(now)
                new_snap = snapshots['RoMa cooperative']
                for field in ['points_world', 'probability', 'source_times', 'source_ids', 'region_ids']:
                    assert np.allclose(old_snap[field], new_snap[field], atol=0, rtol=0, equal_nan=True), field
                save(out/'capacity_change_equivalence.json', dict(passed=True, actual_full_pair=row['pair_id'],
                    input_points=len(truth['ugv'])+len(truth['uav']), stored_surfaces=len(old_snap['points_world']),
                    fields=['points_world','probability','source_times','source_ids','region_ids'], maximum_difference=0))
                del old, old_snap
            tick = time.perf_counter()
            keys, labels, blind = reference(geom, truth)
            ugv_prob, found = maps['UGV only'].query(keys, now)
            entropy = -np.sum(ugv_prob*np.log(np.maximum(ugv_prob, 1e-12)), axis=1)/np.log(24)
            demand = (labels > 0) & (~found | (entropy > c['demand_entropy']))
            hag, known = lower_surface(keys*.2+.1-body)
            low = known & (hag >= -.35) & (hag <= 3)
            predictions = {}
            result = dict(frame=row['frame'], pair_id=row['pair_id'], accepted=rec['accepted'], maps={})
            for mode in maps:
                p, _ = maps[mode].query(keys, now)
                if i == 0:
                    legacy_p, legacy_found = aligned(snapshots[mode], keys)
                    assert np.allclose(p, legacy_p, atol=1e-12, rtol=0)
                    assert np.array_equal(p.sum(1)>0, legacy_found)
                    save(out/('query_equivalence_'+mode.replace(' ', '_')+'.json'), dict(cells=len(keys),
                        passed=True, max_probability_difference=float(np.max(np.abs(p-legacy_p), initial=0))))
                pred = p.argmax(1)
                predictions[mode] = pred
                result['maps'][mode] = {}
                for subset, mask in [('all', labels > 0), ('low3m', low), ('geometric_blind', blind), ('semantic_demand', demand)]:
                    matrix = base.cm(labels, pred, mask & (labels > 0))
                    sums[mode][subset] += matrix
                    result['maps'][mode][subset] = brief(base.summary(matrix))
            g, u = predictions['UGV only'], predictions['RoMa cooperative']
            valid = labels > 0
            change = dict(frame=row['frame'], labelled=int(valid.sum()),
                unknown_to_correct=int((valid & (g == 0) & (u == labels)).sum()),
                unknown_to_wrong=int((valid & (g == 0) & (u != labels) & (u != 0)).sum()),
                wrong_to_correct=int((valid & (g != 0) & (g != labels) & (u == labels)).sum()),
                correct_to_wrong=int((valid & (g == labels) & (u != labels) & (u != 0)).sum()))
            changes.append(change)
            timing['reference_score_ms'] = (time.perf_counter()-tick)*1000
            timing['wall_ms'] = (time.perf_counter()-start)*1000
            timings.append(timing); per.append(result)
            if row['frame'] in c['figure_frames']:
                figures[row['frame']] = figure(out, snapshots, body, row['frame'])
            progress.write(json.dumps(dict(completed=i+1, total=len(pairs), **timing))+'\n'); progress.flush()
            if (i+1) % 10 == 0:
                print(json.dumps(dict(stage='offline_mapping', completed=i+1, total=len(pairs), wall_ms=timing['wall_ms'])), flush=True)
    latency = {k: dict(p50_ms=float(np.median([v[k] for v in timings])), p95_ms=float(np.quantile([v[k] for v in timings], .95)))
               for k in timings[0] if k.endswith('_ms')}
    result = dict(pairs=len(pairs), source='heldout path3; pretrained RoMa transforms reused on exactly the same RGB/native observations',
                  all_valid_returns_ingested=True, prediction_point_sampling=False,
                  scores={mode: {s: base.summary(m) for s, m in subsets.items()} for mode, subsets in sums.items()},
                  transitions={k: sum(r[k] for r in changes) for k in changes[0] if k != 'frame'},
                  registration=dict(accepted=sum(registrations[r['pair_id']]['accepted'] for r in pairs), total=len(pairs)),
                  timing=latency, figure_display_counts=figures,
                  limitations=['camera/native sparse reference', 'frame-cell occurrences repeat surfaces across time',
                               'cached DINO features; head timing excludes DINO and RoMa', 'single-agent simulation odometry',
                               'same-frame first point represents a merged surface; no repeated-point confidence accumulation'])
    save(out/'results.json', result); save(out/'per_frame.json', per); save(out/'timings.json', timings)
    save(out/'events.json', events); save(out/'placement.json', placements); save(out/'transitions.json', changes)
    save(out/'input_sha256.json', provenance)
    print(json.dumps(dict(stage='offline_complete', frames=len(pairs), transitions=result['transitions'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    save(a.output/'run.json', dict(command=__import__('sys').argv, config_sha256=sha256_file(a.config),
                                code_sha256=sha256_file(__file__)))
    offline(load(a.config), a.output)


if __name__ == '__main__':
    main()
