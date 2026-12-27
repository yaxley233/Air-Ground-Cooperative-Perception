"""Native scene policy evidence; never passed to perception or planning."""
import json
import time
from pathlib import Path


def fence_status(client, output, *, enable=False):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    client.call('simRunConsoleCommand', 'LabelAudit.FencePolicy '+str(output)+(' enable' if enable else ''))
    deadline = time.monotonic()+30
    while not output.exists():
        if time.monotonic() > deadline:
            raise TimeoutError('Native fence policy did not reply')
        time.sleep(.05)
    return json.loads(output.read_text())


def require_natural_scene(client, output):
    result = fence_status(client, output, enable=True)
    if not result['enabled'] or result['remaining'] or result['maze_components']:
        raise RuntimeError('Natural scene policy failed: fences or maze remain')
    return result
