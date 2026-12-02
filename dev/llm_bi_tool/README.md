# LLM BI Tool

See [`doc/spec.md`](doc/spec.md).

## Backend quick start

```bash
cd dev/llm_bi_tool
uv sync                                         # Python 3.12 + deps
uv run python scripts/seed_sample_db.py         # data/data.db (deterministic)
uv run uvicorn --factory llm_bi.main:app_factory --reload
uv run pytest                                   # all offline tests
```

Configuration: copy `.env.example` to `.env`. CI: `.github/workflows/llm-bi-tool-backend.yml`.
