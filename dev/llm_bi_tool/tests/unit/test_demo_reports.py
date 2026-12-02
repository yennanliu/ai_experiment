"""scripts/demo_reports.py: the parts that run without a server or an LLM."""

from scripts.demo_reports import REPORTS, report_md


def test_ten_reports_with_unique_names():
    assert len(REPORTS) == 10
    assert len({name for name, _ in REPORTS}) == 10
    assert all(prompts for _, prompts in REPORTS)


def test_results_markdown(tmp_path):
    results = [
        {"name": "A", "report_id": 1, "version": 2,
         "steps": [{"prompt": "p1", "intent": "create_report", "outcome": "saved v1", "seconds": 2.0},
                   {"prompt": "p2", "intent": "unsupported", "outcome": "no preview (HTTP 200): no", "seconds": 3.0}],
         "charts": [{"title": "T", "chart_id": "c1", "rows": 5, "error": None}]},
        {"name": "B", "report_id": None, "version": None,
         "steps": [{"prompt": "p3", "intent": "clarify", "outcome": "no preview", "seconds": 1.0}]},
    ]
    report_md(tmp_path, results, "http://x")
    text = (tmp_path / "results.md").read_text()
    assert "1/2 reports created; 1/3 chat requests saved; 1/1 charts run without error. Median chat time 2.0 s." in text
    assert "| A | p2 | unsupported | no preview (HTTP 200): no | 3.0 |" in text
    assert "| A | T | 5 |  |" in text
