import { test } from 'node:test';
import assert from 'node:assert/strict';
import { kpiModel } from '../../../static/js/lib/kpi.js';
import { example } from './contract.js';

const kpiResult = () => example('get_report_data', 'ok').response.charts.find((c) => c.chart_id === 'c_91b0').result;

function withChange(value, change) {
  const r = structuredClone(kpiResult());
  r.rows = [['2026-11-01', value, change]];
  return r;
}

test('contract KPI (AOV with period-over-period): value, previous, change %, direction', () => {
  const m = kpiModel(kpiResult(), { type: 'kpi', compare: 'period_over_period' });
  assert.equal(m.label, 'AOV');
  assert.equal(m.value, 1284.6);
  assert.equal(m.valueText, 'NT$1,285');
  assert.equal(m.changePct, 0.042);
  assert.equal(m.changeText, '+4.2%');
  assert.equal(m.direction, 'up');
  assert.ok(Math.abs(m.previous - 1284.6 / 1.042) < 1e-9);
  assert.equal(m.previousText, 'NT$1,233');
  assert.equal(m.compareLabel, 'AOV vs previous month');
});

test('single number without comparison', () => {
  const m = kpiModel(example('post_query', 'ok_single_number').response, { type: 'kpi' });
  assert.equal(m.label, 'Order count');
  assert.equal(m.valueText, '412');
  assert.equal(m.changePct, null);
  assert.equal(m.direction, null);
});

test('down and flat', () => {
  assert.equal(kpiModel(withChange(90, -0.1)).direction, 'down');
  assert.equal(kpiModel(withChange(90, -0.1)).changeText, '-10.0%');
  assert.equal(kpiModel(withChange(100, 0)).direction, 'flat');
  assert.equal(kpiModel(withChange(100, 0)).changeText, '0.0%');
});

test('previous NULL or 0 (server sends a NULL change) → no change shown', () => {
  const m = kpiModel(withChange(100, null));
  assert.equal(m.changePct, null);
  assert.equal(m.changeText, null);
  assert.equal(m.direction, null);
  assert.equal(m.previous, null);
});

test('current NULL → em dash and no change', () => {
  const m = kpiModel(withChange(null, 0.1));
  assert.equal(m.valueText, '—');
  assert.equal(m.changePct, null);
});

test('no rows → em dash', () => {
  const r = kpiResult();
  const m = kpiModel({ ...r, rows: [] });
  assert.equal(m.value, null);
  assert.equal(m.valueText, '—');
});

test('uses the last row (the current period)', () => {
  const r = structuredClone(kpiResult());
  r.rows = [['2026-10-01', 1, null], ['2026-11-01', 2, 1]];
  assert.equal(kpiModel(r).value, 2);
  assert.equal(kpiModel(r).changeText, '+100.0%');
});
