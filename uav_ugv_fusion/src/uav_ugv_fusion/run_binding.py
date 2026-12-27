"""Preallocated run identity and byte binding without a session/export hash cycle."""
import hashlib
import json
from pathlib import Path

REQUIRED_CODE_NAMES = {'recording.py','recording_audit.py','lidar_projection.py',
    'RuntimeLabelExport.cpp','check_recording_admission.py','prepare_pair_input.py',
    'run_binding.py'}
REQUIRED_BINARY_NAMES = {'UnrealEditor','libUnrealEditor-AirSim.so',
    'libUnrealEditor-RuntimeLabelExport.so'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def verify_intent(path):
    intent = json.loads(Path(path).read_text())
    if intent.get('schema') != 'fusion-run-intent-v1' or not intent.get('run_id') or not intent.get('episode_id'):
        raise ValueError('Run intent is missing preallocated identity')
    files = intent.get('files')
    if not isinstance(files, list) or not files:
        raise ValueError('Run intent has no byte inventory')
    by_kind={kind:{Path(row['path']).name for row in files if row.get('kind')==kind}
             for kind in ('episode','binary','config','layout','reference','code')}
    if (not REQUIRED_CODE_NAMES <= by_kind['code'] or
        not REQUIRED_BINARY_NAMES <= by_kind['binary'] or
        not {'surface_export.json','surfaces.json.gz'} <= by_kind['reference'] or
        any(not by_kind[kind] for kind in ('episode','config','layout'))):
        raise ValueError('Run intent is missing mandatory code, binary, layout or reference bytes')
    for row in files:
        if sha256(row['path']) != row['sha256']:
            raise ValueError('Run intent input changed: '+row['path'])
    return intent


def finish_manifest(session_dir, intent_path):
    session_dir = Path(session_dir)
    intent = verify_intent(intent_path)
    session = json.loads((session_dir/'session.json').read_text())
    if session.get('run_id') != intent['run_id'] or session.get('run_intent_sha256') != sha256(intent_path):
        raise ValueError('Session and preallocated intent differ')
    files = []
    for path in sorted(session_dir.rglob('*')):
        if path.is_file() and path.name != 'manifest.json':
            files.append(dict(path=str(path.relative_to(session_dir)),sha256=sha256(path),bytes=path.stat().st_size))
    target = session_dir/'manifest.json'
    if target.exists():
        raise ValueError('Refuse to replace existing final manifest')
    target.write_text(json.dumps(dict(schema='fusion-run-final-manifest-v1',run_id=intent['run_id'],
        episode_id=intent['episode_id'],run_intent_path=str(Path(intent_path).resolve()),
        run_intent_sha256=sha256(intent_path),files=files),indent=2)+'\n')
    return target
