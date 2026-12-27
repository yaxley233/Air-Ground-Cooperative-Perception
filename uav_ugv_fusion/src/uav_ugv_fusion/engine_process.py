"""Bounded shutdown of an engine process started by the caller."""
import os
from pathlib import Path
import signal
import time


def stop_engine(pid):
    if not pid:
        return
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 25
    stat = Path('/proc', str(pid), 'stat')
    while time.monotonic() < deadline:
        try:
            if stat.read_text().split()[2] == 'Z':
                return
        except FileNotFoundError:
            return
        time.sleep(.2)
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
