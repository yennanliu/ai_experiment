// KPI tile model from a query result: the metric's value for the current (last) period and,
// with period_over_period, the change from the transform column the server adds.
import { formatValue, NULL_TEXT } from './format.js';

export function kpiModel(result, viz = {}) {
  const cols = result.columns;
  const metric = cols.find((c) => c.name === viz.y?.[0]) ?? cols.find((c) => c.role === 'metric') ?? {};
  const change = cols.find((c) => c.role === 'transform' && c.name.startsWith(`${metric.name}_pop`))
    ?? cols.find((c) => c.role === 'transform' && c.format === 'percent');
  const row = result.rows.at(-1) ?? [];
  const value = row[cols.indexOf(metric)] ?? null;
  const raw = change ? row[cols.indexOf(change)] ?? null : null;
  const changePct = value === null ? null : raw;
  const previous = changePct === null || changePct === -1 ? null : value / (1 + changePct);
  const direction = changePct === null ? null : changePct > 0 ? 'up' : changePct < 0 ? 'down' : 'flat';
  const changeText = changePct === null ? null
    : `${changePct > 0 ? '+' : changePct < 0 ? '-' : ''}${(Math.abs(changePct) * 100).toFixed(1)}%`;
  return {
    label: metric.label ?? metric.name ?? '',
    value, valueText: value === null ? NULL_TEXT : formatValue(value, metric),
    previous, previousText: previous === null ? null : formatValue(previous, metric),
    changePct, changeText, direction,
    compareLabel: change?.label ?? null,
  };
}
