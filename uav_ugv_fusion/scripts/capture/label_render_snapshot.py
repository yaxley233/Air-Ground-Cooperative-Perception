#!/usr/bin/env python3
"""Validate and decode native same-state label renders; nonzero exit on failed gate."""
import argparse
import json
import hashlib
import zipfile
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from uav_ugv_fusion.render_labels import decode_snapshot, decode_basecolor_ids, validate_manifest, read_depth


def save_arrays(path, arrays):
    """Standard lossless NPZ with fast compression for continuous recording."""
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name, array in arrays.items():
            with archive.open(name+'.npy', 'w', force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asanyarray(array), allow_pickle=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    return decode_folder(args.snapshot, args.output)


def decode_folder(snapshot, output):
    snapshot, output = Path(snapshot), Path(output)
    manifest = json.loads((snapshot/'snapshot.json').read_text())
    validate_manifest(manifest)
    output.mkdir(parents=True, exist_ok=False)
    request = manifest['request']
    report = dict(schema='hercules-render-labels-v3', source_snapshot=str(snapshot.resolve()),
                  profile=request['profile'], encoding=manifest['encoding'], sources=manifest['sources'], rules=request['rules'],
                  terrain_semantics=manifest['terrain_semantics'], frames={},
                  evidence_codes={'0':'unknown','4':'same-state engine mesh material','5':'same-state landscape paint substrate'},
                  unknown_reason_codes={'0':'accepted','1':'no in-range surface','2':'unmapped or invalid source','3':'depth changed','4':'original material repeat/restore changed'},
                  same_world_state=True, accepted=True,
                  live_capture=manifest.get('live_capture',False),
                  world_paused=manifest.get('world_paused',True),
                  capture_world_time=manifest['world_time_before'],
                  capture_wall_seconds=manifest.get('capture_wall_seconds'),
                  retained_files_sha256={p.name: file_sha256(p)
                      for p in snapshot.iterdir() if p.is_file() and
                      (p.name == 'snapshot.json' or p.name.endswith('_rgb.png'))})
    for c in request['cameras']:
        name, h, w = c['name'], c['height'], c['width']
        raw = np.fromfile(snapshot/(name+'_semantic.rgba32f'), dtype='<f4').reshape(h,w,4)
        depth = read_depth(snapshot, name, 'depth', h, w, manifest)
        label_depth = read_depth(snapshot, name, 'label_depth', h, w, manifest)
        raw = decode_basecolor_ids(raw, label_depth, stride=4 if 'stride4' in manifest['encoding'] else 1)
        reference_checks = [read_depth(snapshot, name, kind+'_depth', h, w, manifest)
                            for kind in ('repeat','restored')]
        arrays, metrics = decode_snapshot(raw, depth, manifest['sources'], request['rules'], c['fov'], reference_checks)
        report['frames'][name] = metrics
        report['accepted'] &= metrics['near_gate_passed']
        save_arrays(output/(name+'.npz'), arrays)
        print(name, json.dumps({k: metrics[k] for k in ('near_pixels','near_unknown_fraction','near_depth_mismatch_fraction','near_reference_instability_fraction','near_gate_passed')}), flush=True)
    report['canonical_rgb'] = 'source_snapshot/<vehicle>_rgb.png'
    report['storage_profile'] = 'numeric_labels_only_no_visualizations'
    (output/'report.json').write_text(json.dumps(report, indent=2))
    return 0 if report['accepted'] else 2

def file_sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == '__main__':
    sys.exit(main())
