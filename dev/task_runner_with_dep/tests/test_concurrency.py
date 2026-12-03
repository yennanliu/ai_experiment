"""Concurrent HTTP requests against a real server process.

FastAPI runs these (non-async) routes in a thread pool, so requests sent at the
same time really do run at the same time inside the server.

By default a server is started for this module. To test another running server
(for example an older version), set TASK_RUNNER_URL=http://127.0.0.1:PORT.
"""

import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import pytest

from graphgen import random_graph
from oracles import assert_valid_order, simple_paths
from runner import TaskGraph

ROOT = Path(__file__).parent.parent
THREADS = 16

# Two big graphs (at the 1,000-node limit, ~9,000 edges) with the same task names
# but every edge pointing the other way. Runs on them take milliseconds, so a save
# often lands mid-run, and an answer that mixes the two matches neither.
N, K = 1000, 9
FORWARD = {f"n{i}": [f"n{j}" for j in range(i + 1, min(i + K + 1, N))] for i in range(N)}
BACKWARD = {f"n{i}": [f"n{j}" for j in range(i - 1, max(i - K - 1, -1), -1)] for i in range(N)}
FIRST, LAST = "n0", f"n{N - 1}"


def answers(graph):
    """Expected (all, shortest, count+paths) from FIRST / to LAST for a graph."""
    g = TaskGraph(graph)
    count, paths = g.find_paths(FIRST, LAST, limit=100)
    return g.run(FIRST), g.shortest_path(FIRST, LAST), (count, paths)


EXPECTED = {"forward": answers(FORWARD), "backward": answers(BACKWARD)}

# small graphs for the other tests
CHAIN = {f"a{i}": [f"a{i+1}"] for i in range(300)}   # a0 -> a1 -> ... -> a300
CHAIN_ORDER = [f"a{i}" for i in range(301)]


# ---------- server and HTTP helpers ----------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def url():
    if os.environ.get("TASK_RUNNER_URL"):
        yield os.environ["TASK_RUNNER_URL"].rstrip("/")
        return
    port = _free_port()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app:app", "--port", str(port)],
                            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(base + "/graph", timeout=1)
                break
            except OSError:
                time.sleep(0.1)
        else:
            pytest.fail("server did not start")
        yield base
    finally:
        proc.terminate()
        proc.wait()


_local = threading.local()


def call(base, method, path, body=None):
    """(status, parsed JSON body or None). One kept-alive connection per thread,
    so thousands of requests do not use up the machine's local ports."""
    conns = _local.__dict__.setdefault("conns", {})
    for attempt in range(2):
        if base not in conns:
            u = urlsplit(base)
            conns[base] = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
        conn = conns[base]
        try:
            data = None if body is None else json.dumps(body)
            conn.request(method, path, body=data, headers={"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            return r.status, (json.loads(raw) if r.status == 200 else None)
        except (http.client.HTTPException, ConnectionError):
            conn.close()
            del conns[base]  # server closed the kept-alive connection: reconnect once
            if attempt:
                raise


def at_once(jobs, threads=THREADS):
    """Run zero-argument functions concurrently; return their results in order."""
    with ThreadPoolExecutor(threads) as pool:
        return list(pool.map(lambda job: job(), jobs))


def put(base, graph):
    assert call(base, "PUT", "/graph", graph)[0] == 200


# ---------- many readers, one graph ----------

def test_concurrent_runs_on_one_graph_all_modes(url):
    g = random_graph(25, density=0.3, seed=11)
    put(url, g)
    nodes = list(g)
    bodies = []
    for i in range(300):
        s, e = nodes[i % len(nodes)], nodes[(i * 7) % len(nodes)]
        bodies.append([{"start": s}, {"start": s, "mode": "shortest", "end": e},
                       {"start": s, "mode": "count", "end": e}][i % 3])

    results = at_once([lambda b=b: call(url, "POST", "/run", b) for b in bodies])

    for body, (status, data) in zip(bodies, results):
        assert status == 200, body
        s = body["start"]
        if body.get("mode", "all") == "all":
            assert_valid_order(g, s, data["order"])
        elif body["mode"] == "shortest":
            routes = simple_paths(g, s, body["end"])
            assert (data["path"] is None) == (not routes)
            if routes:
                assert len(data["path"]) == min(map(len, routes))
        else:
            routes = simple_paths(g, s, body["end"])
            assert data["count"] == len(routes)
            assert all(p in routes for p in data["paths"])
            if not data["truncated"]:
                assert sorted(data["paths"]) == sorted(routes)


def test_identical_concurrent_requests_get_identical_answers(url):
    put(url, random_graph(30, density=0.4, seed=5))
    body = {"start": "A", "mode": "count", "end": "AD"}
    results = at_once([lambda: call(url, "POST", "/run", body)] * 200)
    assert len({json.dumps(r) for r in results}) == 1
    assert results[0][0] == 200


# ---------- readers while the graph is being replaced ----------

def test_runs_during_saves_see_one_whole_graph(url):
    """Every answer must come from FORWARD or from BACKWARD, never a mix, never an error."""
    put(url, FORWARD)
    modes = [{"start": FIRST},
             {"start": FIRST, "mode": "shortest", "end": LAST},
             {"start": FIRST, "mode": "count", "end": LAST}]
    jobs = []
    for i in range(300):
        jobs.append(("save", lambda i=i: call(url, "PUT", "/graph", FORWARD if i % 2 else BACKWARD)))
        for m in modes:
            jobs.append((m.get("mode", "all"), lambda m=m: call(url, "POST", "/run", m)))
    results = at_once([job for _, job in jobs])

    statuses = [status for status, _ in results]
    assert statuses.count(200) == len(results), f"non-200 responses: {sorted(set(statuses))}"
    mixed = 0
    for (kind, _), (_, data) in zip(jobs, results):
        allowed = EXPECTED.values()
        if kind == "all":
            mixed += all(data["order"] != (a[0] or None) for a in allowed)
        elif kind == "shortest":
            mixed += all(data["path"] != a[1] for a in allowed)
        elif kind == "count":
            mixed += all((data["count"], data["paths"]) != a[2] for a in allowed)
    assert mixed == 0, f"{mixed} runs saw a half-saved graph"


def test_reads_during_saves_return_a_whole_saved_graph(url):
    graphs = [{f"g{k}_{i}": [f"g{k}_{i+1}"] for i in range(200)} for k in range(8)]
    saved = {json.dumps(g, sort_keys=True) for g in graphs}
    put(url, graphs[0])

    jobs = []
    for i in range(400):
        jobs.append(lambda g=graphs[i % 8]: call(url, "PUT", "/graph", g))
        jobs.append(lambda: call(url, "GET", "/graph"))
    results = at_once(jobs)

    for status, data in results:
        assert status == 200
        assert json.dumps(data, sort_keys=True) in saved, "read a mix of two saved graphs"
    final = call(url, "GET", "/graph")[1]
    assert json.dumps(final, sort_keys=True) in saved


def test_random_generation_during_runs(url):
    """Generated graphs all contain A; runs from A never fail while graphs are swapped."""
    put(url, random_graph(10, seed=0))
    jobs = []
    for i in range(300):
        jobs.append(lambda i=i: call(url, "POST", "/graph/random", {"nodes": 10 + i % 20, "seed": i, "cycle": i % 4 == 0}))
        jobs.append(lambda: call(url, "POST", "/run", {"start": "A"}))
    for status, data in at_once(jobs):
        assert status == 200
        if "order" in data and data["ok"]:
            assert data["order"][0] == "A"


def test_bad_requests_do_not_disturb_good_ones(url):
    put(url, CHAIN)
    bad = [lambda: call(url, "PUT", "/graph", {"A": "not a list"}),
           lambda: call(url, "POST", "/run", {"start": "nope"}),
           lambda: call(url, "POST", "/run", {"start": "a0", "mode": "count"})]
    good = lambda: call(url, "POST", "/run", {"start": "a0"})
    jobs = [bad[i % 3] if i % 2 else good for i in range(300)]
    for job, (status, data) in zip(jobs, at_once(jobs)):
        if job is good:
            assert status == 200 and data["order"] == CHAIN_ORDER
        else:
            assert status in (404, 422)
    assert call(url, "GET", "/graph")[1] == CHAIN
