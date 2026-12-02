"""The e2e script itself keeps working (small run: starts a real server)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent


def test_e2e_script_passes():
    r = subprocess.run([sys.executable, "scripts/e2e.py", "--rounds", "6"],
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "PASSED" in r.stdout
