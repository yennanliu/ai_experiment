"""E2E launcher: the real app on a fresh seeded DB, with a scripted fake LLM.

    uv run python tests/frontend/e2e/server.py --port 8766

Test-only route (this launcher only, not the app): POST /__e2e/llm-script {"actions": [...]}
replaces the fake LLM's script; each /api/chat call consumes one action (two on a repair).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import uvicorn
from fastapi import Body

from llm_bi.main import create_app
from llm_bi.nl.llm_client import FakeClient
from llm_bi.settings import Settings

ROOT = Path(__file__).resolve().parents[3]  # dev/llm_bi_tool


def build(workdir: Path):
    data_db = workdir / "data.db"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "seed_sample_db.py"), "--out", str(data_db)],
                   check=True, cwd=ROOT, stdout=subprocess.DEVNULL)
    llm = FakeClient()
    settings = Settings(data_db_path=data_db, app_db_path=workdir / "app.db", semantic_dir=ROOT / "semantic",
                        static_dir=ROOT / "static", llm_provider="fake")
    app = create_app(settings, llm=llm)

    def set_script(actions: list[dict] = Body(..., embed=True)) -> dict:
        llm.script = list(actions)
        return {"queued": len(llm.script)}

    app.add_api_route("/__e2e/llm-script", set_script, methods=["POST"])
    # create_app mounts static/ at "/" last; move the test route in front of it.
    app.router.routes.insert(0, app.router.routes.pop())
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="llmbi-e2e-") as tmp:
        uvicorn.run(build(Path(tmp)), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
