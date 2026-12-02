"""Result checks (FR-4.8, tech design §8): flag results that look wrong."""

from __future__ import annotations

from dataclasses import dataclass

GROUP_ROLES = ("time", "dimension")
TOLERANCE = 0.01


@dataclass(frozen=True)
class Warning:
    code: str
    message: str
    column: str | None = None

    def to_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "column": self.column}


def _fmt(value: float) -> str:
    return f"{value:,.2f}".rstrip("0").rstrip(".")


def check_result(columns, rows, truncated: bool, range_text: str | None = None, total_rows_hint: int | None = None) -> list[Warning]:
    warnings: list[Warning] = []
    if not rows:
        where = f" for {range_text}" if range_text else ""
        warnings.append(Warning("empty_result", f"No data{where} with these filters."))
        return warnings
    if truncated:
        of = f" of {total_rows_hint:,}" if total_rows_hint else ""
        warnings.append(Warning("truncated", f"Showing the first {len(rows):,}{of} rows."))

    for i, col in enumerate(columns):
        if col.role in ("metric", "transform"):
            missing = sum(1 for row in rows if row[i] is None)
            if missing and col.role == "metric":
                noun = "value" if missing == 1 else "values"
                warnings.append(Warning("null_metric", f"{missing} {noun} of {col.label} {'is' if missing == 1 else 'are'} missing (shown as —).", col.name))
            # A share can't pass 100%; a change vs the previous period can (+250% is fine).
            if col.format == "percent" and not col.name.endswith("_pop_change") and any(row[i] is not None and row[i] > 1 + 1e-9 for row in rows):
                warnings.append(Warning("share_over_100", f"{col.label} is above 100% somewhere; check the definition.", col.name))

    keys = [i for i, c in enumerate(columns) if c.role in GROUP_ROLES]
    if keys:
        seen = set()
        for row in rows:
            key = tuple(row[i] for i in keys)
            if key in seen:
                warnings.append(Warning("duplicate_group_keys", "Some groups appear more than once; numbers may be double counted."))
                break
            seen.add(key)
    return warnings


def reconcile(columns, rows, totals: dict[str, float | None]) -> list[Warning]:
    """For additive metrics: the groups must add up to the ungrouped total."""
    warnings = []
    for i, col in enumerate(columns):
        if col.name not in totals:
            continue
        grouped = sum(row[i] or 0 for row in rows)
        total = totals[col.name] or 0
        if abs(grouped - total) > TOLERANCE:
            warnings.append(
                Warning(
                    "reconciliation_mismatch",
                    f"{col.label} by group adds up to {_fmt(grouped)} but the total is {_fmt(total)}; the numbers may be wrong.",
                    col.name,
                )
            )
    return warnings
