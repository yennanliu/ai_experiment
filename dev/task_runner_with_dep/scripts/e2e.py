"""End-to-end test: start the real app, drive it over HTTP, check every mode.

    uv run python scripts/e2e.py                    # starts its own server
    uv run python scripts/e2e.py --rounds 200       # more random graphs
    uv run python scripts/e2e.py --url http://127.0.0.1:8000   # use a running app (its graph is overwritten)
    uv run python scripts/e2e.py -v --rounds 2      # print every input graph and every output

On a failure it always prints the graph, the request, and the response that failed.

Checks, in every mode (all / shortest / count):
  1. every example in examples.json gives its expected result;
  2. random graphs (with and without cycles, from POST /graph/random) agree with
     independent oracles: graphlib for cycles, brute-force route listing for
     shortest path, path count and the path list;
  3. error handling (404 / 422) and the web page.
The oracles below share no code with runner.py.
"""

import argparse
import json
import random
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_PATHS = 100  # must match app.MAX_PATHS


# ---------- HTTP ----------

def dump(obj) -> str:
    return json.dumps(obj, ensure_ascii=False)


class Client:
    def __init__(self, base: str, verbose: bool = False):
        self.base = base.rstrip("/")
        self.verbose = verbose
        self.graph = None  # the graph currently on the server
        self.last = None   # (request, response) of the last /run, for failure reports

    def log(self, line: str) -> None:
        if self.verbose:
            print(line)

    def show_graph(self, title: str, g) -> None:
        self.graph = g
        self.log(f"\n--- {title}\ngraph: {dump(g)}")

    def call(self, method: str, path: str, body=None) -> tuple[int, object]:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method=method,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read().decode()
                return r.status, (json.loads(raw) if "json" in r.headers.get("Content-Type", "") else raw)
        except urllib.error.HTTPError as e:
            return e.code, None

    def put_graph(self, g, title: str = ""):
        status, body = self.call("PUT", "/graph", g)
        assert status == 200, f"PUT /graph -> {status}"
        self.show_graph(title, g)
        return body

    def run(self, start, mode="all", end=None):
        body = {"start": start, "mode": mode} | ({"end": end} if end is not None else {})
        status, data = self.call("POST", "/run", body)
        self.last = (body, data if status == 200 else f"HTTP {status}")
        assert status == 200, f"POST /run {body} -> {status}"
        args = f"start={start}" + (f" end={end}" if end is not None else "")
        self.log(f"  {mode:<8} {args:<14} -> {dump(data)}")
        return data


# ---------- independent oracles ----------

def reachable(g, start):
    seen, todo = {start}, [start]
    while todo:
        for n in g.get(todo.pop(), []):
            if n not in seen:
                seen.add(n)
                todo.append(n)
    return seen


def has_cycle(g, start):
    sub = {n: g.get(n, []) for n in reachable(g, start)}
    try:
        tuple(TopologicalSorter(sub).static_order())
        return False
    except CycleError:
        return True


def simple_paths(g, start, end):
    out, stack = [], [[start]]
    while stack:
        p = stack.pop()
        if p[-1] == end:
            out.append(p)
            continue
        stack.extend(p + [n] for n in set(g.get(p[-1], [])) if n not in p)
    return out


def is_path(g, p, start, end):
    return p[0] == start and p[-1] == end and all(b in g.get(a, []) for a, b in zip(p, p[1:]))


def check_all(g, start, data):
    if has_cycle(g, start):
        assert data == {"ok": False, "order": None}, data
        return
    order = data["order"]
    assert data["ok"] and order[0] == start
    assert sorted(order) == sorted(reachable(g, start)), "wrong set of tasks ran"
    pos = {n: i for i, n in enumerate(order)}
    for n in order:
        for nxt in g.get(n, []):
            assert pos[n] < pos[nxt], f"{nxt} ran before {n}"


def check_shortest(g, start, end, data):
    paths = simple_paths(g, start, end)
    if not paths:
        assert data == {"ok": False, "path": None}, data
        return
    assert data["ok"] and is_path(g, data["path"], start, end), data
    assert len(data["path"]) == min(map(len, paths)), "not the shortest"


def check_count(g, start, end, data):
    if has_cycle(g, start):
        assert data == {"ok": False, "count": None, "paths": None}, data
        return
    expected = simple_paths(g, start, end)
    assert data["ok"] and data["count"] == len(expected), f"count {data['count']} != {len(expected)}"
    got = data["paths"]
    assert len(got) == min(len(expected), MAX_PATHS)
    assert len({tuple(p) for p in got}) == len(got), "duplicate path"
    assert all(is_path(g, p, start, end) for p in got), "invalid path"


# ---------- test phases ----------

def phase_examples(c: Client) -> int:
    examples = json.loads((ROOT / "examples.json").read_text())
    for ex in examples:
        c.put_graph(ex["graph"], f"example {ex['name']}")
        s, e = ex["start"], ex["end"]
        exp_all = {"ok": ex["all"] is not False, "order": ex["all"] or None}
        exp_short = {"ok": ex["shortest"] is not None, "path": ex["shortest"]}
        exp_count = ({"ok": False, "count": None, "paths": None} if ex["count"] is False
                     else {"ok": True, "count": ex["count"], "paths": ex["paths"][:MAX_PATHS]})
        for mode, exp in [("all", exp_all), ("shortest", exp_short), ("count", exp_count)]:
            got = c.run(s) if mode == "all" else c.run(s, mode, e)  # check each call before the next
            assert got == exp, f"{ex['name']} [{mode}]: expected {dump(exp)}"
    return len(examples) * 3


def phase_random(c: Client, rounds: int, seed: int) -> tuple[int, int]:
    rng = random.Random(seed)
    checks = cycles = 0
    for i in range(rounds):
        cycle = i % 3 == 0  # a third of the graphs have a cycle
        body = {"nodes": rng.randint(2, 12), "density": rng.choice([0.1, 0.3, 0.5]),
                "seed": rng.randrange(10**6), "cycle": cycle}
        status, g = c.call("POST", "/graph/random", body)
        assert status == 200, f"POST /graph/random -> {status}"
        assert c.call("GET", "/graph")[1] == g, "random graph not saved"
        c.show_graph(f"random graph {i + 1}/{rounds} {dump(body)}", g)
        cycles += has_cycle(g, "A")
        nodes = list(g)
        for start in nodes:
            check_all(g, start, c.run(start))
            checks += 1
        for _ in range(5):
            s, e = rng.choice(nodes), rng.choice(nodes)
            check_shortest(g, s, e, c.run(s, "shortest", e))
            check_count(g, s, e, c.run(s, "count", e))
            checks += 2
    assert cycles == len(range(0, rounds, 3)), "cycle option did not always make a cycle"
    return checks, cycles


def phase_errors(c: Client) -> int:
    c.put_graph({"A": ["B"], "B": []}, "error handling")
    cases = [
        ("POST", "/run", {"start": "Z"}, 404),
        ("POST", "/run", {"start": "A", "mode": "shortest", "end": "Z"}, 404),
        ("POST", "/run", {"start": "A", "mode": "count"}, 422),
        ("POST", "/run", {"start": "A", "mode": "fastest", "end": "B"}, 422),
        ("POST", "/run", {"start": None}, 422),
        ("PUT", "/graph", {"A": "B"}, 422),
        ("PUT", "/graph", None, 422),
        ("POST", "/graph/random", {"nodes": 0}, 422),
    ]
    for method, path, body, want in cases:
        status, _ = c.call(method, path, body)
        c.last = ({"call": f"{method} {path}", "body": body}, f"HTTP {status}")
        c.log(f"  {method} {path} {dump(body)} -> HTTP {status}")
        assert status == want, f"{method} {path} {body}: {status} != {want}"
    status, html = c.call("GET", "/")
    assert status == 200 and all(f'id="{i}"' in html for i in ["mode", "end", "run", "random", "paths"])
    return len(cases) + 1


# ---------- server ----------

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server() -> tuple[subprocess.Popen, str]:
    port = free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--port", str(port)],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            urllib.request.urlopen(url + "/graph", timeout=1)
            return proc, url
        except OSError:
            if proc.poll() is not None:
                raise SystemExit("server failed to start")
            time.sleep(0.1)
    proc.kill()
    raise SystemExit("server did not become ready")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", help="test an already running app instead of starting one")
    ap.add_argument("--rounds", type=int, default=60, help="random graphs to test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("-v", "--verbose", action="store_true", help="print every input graph and output")
    args = ap.parse_args()

    proc, url = (None, args.url) if args.url else start_server()
    print(f"e2e against {url}")
    t0 = time.time()
    try:
        c = Client(url, args.verbose)
        n = phase_examples(c)
        print(f"{chr(10) if args.verbose else ''}  examples      ok  ({n} checks)")
        n, cycles = phase_random(c, args.rounds, args.seed)
        print(f"  random graphs ok  ({args.rounds} graphs, {cycles} with a cycle, {n} checks)")
        n = phase_errors(c)
        print(f"  errors + page ok  ({n} checks)")
    except AssertionError as e:
        print(f"\nFAILED: {e}")
        if c.graph is not None:
            print(f"  graph:    {dump(c.graph)}")
        if c.last is not None:
            print(f"  request:  {dump(c.last[0])}")
            print(f"  response: {c.last[1] if isinstance(c.last[1], str) else dump(c.last[1])}")
        return 1
    finally:
        if proc:
            proc.terminate()
            proc.wait()
    print(f"PASSED in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
