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


def test_e2e_verbose_prints_graph_and_output():
    r = subprocess.run([sys.executable, "scripts/e2e.py", "--rounds", "1", "-v"],
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    # the input graph is printed as JSON, and each mode's output after "->"
    assert 'graph: {"A": ["B", "C"], "B": ["D"], "C": ["D"], "D": []}' in out
    assert 'all      start=A        -> {"ok": true, "order": ["A", "B", "C", "D"]}' in out
    assert 'shortest start=A end=D  -> {"ok": true, "path": ["A", "B", "D"]}' in out
    assert 'count    start=A end=D  -> {"ok": true, "count": 2, "paths": [["A", "B", "D"], ["A", "C", "D"]], "truncated": false}' in out
    assert "random graph 1" in out


def test_e2e_quiet_by_default():
    r = subprocess.run([sys.executable, "scripts/e2e.py", "--rounds", "1"],
                       cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert "graph:" not in r.stdout


def test_e2e_uses_shared_oracles_and_no_copied_limit():
    src = (ROOT / "scripts" / "e2e.py").read_text()
    assert "from oracles import" in src
    assert "MAX_PATHS" not in src
    for name in ["def reachable", "def has_cycle", "def simple_paths", "def is_path"]:
        assert name not in src, f"{name} is duplicated in e2e.py"
