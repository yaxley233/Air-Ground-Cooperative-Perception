"""The user's collection scope is stronger than a successful recording audit."""
import json
from pathlib import Path
from .run_binding import sha256

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT/'configs/recording_semantic_baseline_v19_20261117.json'

# These are implementation/evidence gaps, not operator acknowledgements. A flag
# or a signed report must not turn them into capabilities. Remove each only when
# the corresponding native-data construction and raw validation are implemented.
COLLECTION_BLOCKERS = (
    'P1: moving-scan point/image alignment has not been independently admitted for the recording envelope',
    'P2: natural rigid collision, terrain/multilayer support and body clearance sources are not yet fully preserved and validated',
)


def verify_semantic_baseline(settings_path, root=ROOT, baseline_path=BASELINE):
    baseline = json.loads(Path(baseline_path).read_text())
    if baseline.get('schema') != 'fusion-continuous-semantic-baseline-v1':
        raise ValueError('Invalid accepted semantic baseline')
    checked = []
    for row in baseline['files']:
        path = Path(root)/row['path']
        if sha256(path) != row['sha256']:
            raise ValueError('Accepted online semantic pipeline changed: '+row['path'])
        checked.append(row['path'])
    settings = json.loads(Path(settings_path).read_text())
    for agent, camera in (('Drone1', 'bottom_center'), ('Husky1', 'front_center')):
        if settings['Vehicles'][agent]['Cameras'][camera] != baseline['cameras'][agent]:
            raise ValueError('Accepted task camera configuration changed: '+agent)
    rules = json.loads((Path(root)/'configs/render_label_rules.json').read_text())
    if rules['quality_gate'] != baseline['quality_gate']:
        raise ValueError('Accepted semantic quality gate changed')
    return dict(baseline_sha256=sha256(baseline_path), verified_files=checked,
        source_run_id=baseline['source_run_id'], task_cameras_unchanged=True,
        quality_gate_unchanged=True, pixel_quality_claim='Baseline preservation, not a new scene quality measurement')


def require_collection_ready(purpose):
    if purpose not in ('complete_dataset', 'pipeline_trial'):
        raise ValueError('Unknown collection purpose')
    if purpose == 'complete_dataset' and COLLECTION_BLOCKERS:
        raise ValueError('Full dataset collection is not admitted under the no-recapture contract:\n- '+
                         '\n- '.join(COLLECTION_BLOCKERS)+
                         '\nUse --purpose pipeline_trial only for explicitly non-final engineering recordings.')
