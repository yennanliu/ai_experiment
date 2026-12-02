"""Build 10 demo reports through the real chat API, in a fresh project folder.

Each report goes through the user's path: a chat request returns a preview,
which is saved like the UI's Save button (POST /api/reports for a new report,
PUT /api/reports/{id} with base_version after that). Then the report's data is
fetched to check that every chart runs.

    uv run --env-file .env python scripts/demo_reports.py --project /tmp/llm-bi-demo
    uv run --env-file .env python scripts/demo_reports.py --project /tmp/llm-bi-demo --serve   # keep the server up

The project folder gets its own sample data.db and an empty app.db; your own
data/ folder is not touched. Needs LLM_API_KEY (real model calls: about 25).
The functions that need a server or the LLM are excluded from coverage;
tests/unit/test_demo_reports.py covers the rest.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name → chat requests: the first creates the report, the rest add charts to it.
REPORTS = [
    ("Sales overview", ["monthly revenue this year", "revenue by region", "AOV this month as a KPI tile compared with last month"]),
    ("Regional performance", ["monthly revenue by region for the last 6 months", "top 3 regions by order count"]),
    ("Product mix", ["units sold by product category", "top 3 product categories by units sold"]),
    ("Order health", ["share of orders by status", "refunded orders by month this year"]),
    ("Customer base", ["how many customers in each region", "average orders per customer by region"]),
    ("Customer cohorts", ["revenue by customer cohort month", "order count by cohort month"]),
    ("Weekly pulse", ["weekly orders for the last 12 weeks", "weekly AOV for the last 12 weeks with change vs previous week"]),
    ("Big tickets", ["number of large orders by quarter this year", "revenue by price band"]),
    ("Year over year", ["revenue by year, all time", "revenue by quarter last year"]),
    ("North focus", ["monthly revenue in North this year", "units sold in North by product category"]),
]


def call(base: str, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:  # pragma: no cover
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read() or b"{}")


def free_port() -> int:  # pragma: no cover
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(project: Path, port: int) -> subprocess.Popen:  # pragma: no cover
    env = {**os.environ, "DATA_DB_PATH": str(project / "data.db"), "APP_DB_PATH": str(project / "app.db"),
           "SEMANTIC_DIR": str(ROOT / "semantic"), "STATIC_DIR": str(ROOT / "static")}
    log = open(project / "server.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "--factory", "llm_bi.main:app_factory",
                             "--host", "127.0.0.1", "--port", str(port)], env=env, stdout=log, stderr=log, cwd=ROOT)
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/api/metrics", timeout=1)
            return proc
        except OSError:
            time.sleep(0.5)
    proc.terminate()
    sys.exit(f"server did not start; see {project / 'server.log'}")


def save(base: str, resp: dict, prompt: str) -> dict | None:  # pragma: no cover
    p = resp["preview"]
    if p.get("target_report_id") is None:
        body = {"name": p["doc"]["name"], "charts": p["doc"]["charts"], "source": "nl", "prompt": prompt}
        if p["doc"].get("description"):
            body["description"] = p["doc"]["description"]
        status, saved = call(base, "POST", "/api/reports", body)
    else:
        status, saved = call(base, "PUT", f"/api/reports/{p['target_report_id']}",
                             {"base_version": p["base_version"], "doc": p["doc"], "source": "nl", "prompt": prompt})
    return saved if status in (200, 201) else None


def build_report(base: str, name: str, prompts: list[str]) -> dict:  # pragma: no cover
    row = {"name": name, "report_id": None, "version": None, "steps": []}
    for i, text in enumerate(prompts):
        request = f"Create a new report called '{name}' with a chart of {text}" if i == 0 else f"Add a chart: {text}"
        context = {"report_id": row["report_id"], "version": row["version"]} if row["report_id"] else {}
        t0 = time.monotonic()
        status, resp = call(base, "POST", "/api/chat", {"text": request, "context": context})
        step = {"prompt": text, "intent": resp.get("intent"), "seconds": round(time.monotonic() - t0, 1)}
        if status != 200 or "preview" not in resp:
            step["outcome"] = f"no preview (HTTP {status}): {resp.get('message') or resp.get('errors')}"
        else:
            saved = save(base, resp, request)
            if saved:
                row["report_id"], row["version"] = saved["id"], saved["version"]
                step["outcome"] = f"saved v{saved['version']}"
            else:
                step["outcome"] = "save failed"
        row["steps"].append(step)
    if row["report_id"]:
        _, data = call(base, "GET", f"/api/reports/{row['report_id']}/data")
        row["charts"] = [
            {"title": None, "chart_id": c["chart_id"],
             "rows": c["result"]["row_count"] if "result" in c else None,
             "error": None if "result" in c else c["error"]["errors"][0]["code"]}
            for c in data.get("charts", [])
        ]
        _, report = call(base, "GET", f"/api/reports/{row['report_id']}")
        titles = {c["id"]: c["title"] for c in report["doc"]["charts"]}
        for c in row["charts"]:
            c["title"] = titles.get(c["chart_id"])
    return row


def main() -> None:  # pragma: no cover
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", type=Path, required=True, help="new folder for data.db, app.db and server.log")
    parser.add_argument("--port", type=int, default=0, help="default: a free port")
    parser.add_argument("--serve", action="store_true", help="keep the server running afterwards")
    parser.add_argument("--fresh", action="store_true", help="delete the project folder first")
    args = parser.parse_args()
    if not os.environ.get("LLM_API_KEY"):
        sys.exit("LLM_API_KEY is not set (run with: uv run --env-file .env python scripts/demo_reports.py ...)")

    project = args.project.resolve()
    if args.fresh and project.exists():
        shutil.rmtree(project)
    if (project / "app.db").exists():
        sys.exit(f"{project} already has an app.db; pass --fresh or choose a new folder")
    project.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "seed_sample_db.py"), "--out", str(project / "data.db")],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)

    port = args.port or free_port()
    base = f"http://127.0.0.1:{port}"
    proc = start_server(project, port)
    try:
        results = []
        for name, prompts in REPORTS:
            row = build_report(base, name, prompts)
            results.append(row)
            ok = sum(1 for s in row["steps"] if s["outcome"].startswith("saved"))
            print(f"{name:22} {ok}/{len(prompts)} charts saved", flush=True)
        (project / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
        report_md(project, results, base)
        print(f"\nResults: {project / 'results.md'}")
        if args.serve:
            print(f"Server: {base}  (Ctrl+C to stop)")
            proc.wait()
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()


def report_md(project: Path, results: list[dict], base: str) -> None:
    steps = [s for r in results for s in r["steps"]]
    saved = sum(1 for s in steps if s["outcome"].startswith("saved"))
    charts = [c for r in results for c in r.get("charts", [])]
    running = sum(1 for c in charts if c["error"] is None)
    lines = [
        "# Demo reports", "",
        f"{sum(1 for r in results if r['report_id'])}/{len(results)} reports created; "
        f"{saved}/{len(steps)} chat requests saved; {running}/{len(charts)} charts run without error. "
        f"Median chat time {sorted(s['seconds'] for s in steps)[len(steps) // 2]} s.", "",
        "| Report | Request | Intent | Outcome | s |", "|---|---|---|---|---|",
    ]
    for r in results:
        for s in r["steps"]:
            lines.append(f"| {r['name']} | {s['prompt']} | {s['intent']} | {s['outcome']} | {s['seconds']} |")
    lines += ["", "| Report | Chart | Rows | Error |", "|---|---|---|---|"]
    for r in results:
        for c in r.get("charts", []):
            lines.append(f"| {r['name']} | {c['title']} | {c['rows']} | {c['error'] or ''} |")
    (project / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
