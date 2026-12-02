"""B3: for additive metrics, the groups add up to the ungrouped total (FR-4.8)."""

import pytest

from llm_bi.semantic.validator import ValidationFailed, validate
from tests.compile_helpers import NOW, compiled, run


def pairs(model):
    for metric in sorted(model.metrics):
        if not model.metrics[metric].additive:
            continue
        for dim in sorted(model.dimensions):
            try:
                validate({"metrics": [metric], "dimensions": [dim]}, model, now=NOW)
            except ValidationFailed:
                continue  # e.g. fan-out joins, refused by design
            yield metric, dim


def test_there_are_pairs_to_check(fixture_model):
    assert len(list(pairs(fixture_model))) >= 15


def test_groups_add_up_to_total(fixture_model, fixture_db):
    for metric, dim in pairs(fixture_model):
        (total,) = run(fixture_db, compiled(fixture_model, {"metrics": [metric]}))[0]
        groups = run(fixture_db, compiled(fixture_model, {"metrics": [metric], "dimensions": [dim]}))
        grouped = sum(row[-1] or 0 for row in groups)
        assert grouped == pytest.approx(total or 0), (metric, dim, groups)
