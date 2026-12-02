import { test } from 'node:test';
import assert from 'node:assert/strict';
import { toChartConfig, ChartDataError, MAX_POINTS, UNKNOWN_COLOR } from '../../../static/js/lib/chart_config.js';
import { example } from './contract.js';

const monthly = () => example('post_query', 'ok_monthly_revenue_by_region').response;
const warned = () => example('post_query', 'ok_with_warnings').response;
const LINE = { type: 'line', x: 'month', y: ['revenue'], series: 'region' };

test('multi-series line: one dataset per series value, labels formatted by grain', () => {
  const cfg = toChartConfig(monthly(), LINE);
  assert.equal(cfg.type, 'line');
  assert.deepEqual(cfg.data.labels, ['Sep 2026', 'Oct 2026', 'Nov 2026']);
  assert.deepEqual(cfg.data.datasets.map((d) => d.label), ['North', 'South', 'East', '(unknown)']);
  assert.deepEqual(cfg.data.datasets[0].data, [182300, 190120, 201480]);
});

test('(unknown) group is kept and drawn in grey', () => {
  const unknown = toChartConfig(monthly(), LINE).data.datasets.find((d) => d.label === '(unknown)');
  assert.ok(unknown);
  assert.equal(unknown.borderColor, UNKNOWN_COLOR);
});

test('a missing series × x combination is a gap, not 0', () => {
  const unknown = toChartConfig(monthly(), LINE).data.datasets.find((d) => d.label === '(unknown)');
  assert.deepEqual(unknown.data, [null, 3100, null]);
});

test('NULL values become gaps (null), not 0', () => {
  const cfg = toChartConfig(warned(), LINE);
  const west = cfg.data.datasets.find((d) => d.label === 'West');
  assert.deepEqual(west.data, [null, null]);
  assert.equal(cfg.options.spanGaps, false);
});

test('single-series bar keeps (unknown) as a grey category', () => {
  const r = { ...monthly(), rows: monthly().rows.filter((x) => x[0] === '2026-10-01').map((x) => [x[1], x[2]]),
    columns: monthly().columns.slice(1) };
  const cfg = toChartConfig(r, { type: 'bar', x: 'region', y: ['revenue'] });
  assert.equal(cfg.type, 'bar');
  assert.deepEqual(cfg.data.labels, ['North', 'South', 'East', '(unknown)']);
  assert.equal(cfg.data.datasets.length, 1);
  assert.equal(cfg.data.datasets[0].label, 'Revenue');
  assert.equal(cfg.data.datasets[0].backgroundColor[3], UNKNOWN_COLOR);
});

test('pie: labels from x, one dataset, one colour per slice', () => {
  const r = { ...monthly(), rows: [['paid', 1240], ['refunded', 61], ['cancelled', 38]],
    columns: [{ name: 'status', label: 'Status', role: 'dimension', type: 'string', format: null },
      { name: 'order_count', label: 'Order count', role: 'metric', type: 'number', format: 'integer' }] };
  const cfg = toChartConfig(r, { type: 'pie', x: 'status', y: ['order_count'] });
  assert.equal(cfg.type, 'pie');
  assert.deepEqual(cfg.data.labels, ['paid', 'refunded', 'cancelled']);
  assert.deepEqual(cfg.data.datasets[0].data, [1240, 61, 38]);
  assert.equal(cfg.data.datasets[0].backgroundColor.length, 3);
});

test('stacked bar sets both axes stacked; others are not stacked', () => {
  const cfg = toChartConfig(monthly(), { ...LINE, type: 'bar', stacked: true });
  assert.equal(cfg.options.scales.x.stacked, true);
  assert.equal(cfg.options.scales.y.stacked, true);
  assert.ok(!toChartConfig(monthly(), LINE).options.scales.y.stacked);
});

test('several metrics without series: one dataset per metric', () => {
  const r = { ...monthly(),
    columns: [monthly().columns[0],
      { name: 'revenue', label: 'Revenue', role: 'metric', type: 'number', format: 'currency' },
      { name: 'aov', label: 'AOV', role: 'metric', type: 'number', format: 'currency' }],
    rows: [['2026-09-01', 10, 1], ['2026-10-01', 20, null]] };
  const cfg = toChartConfig(r, { type: 'line' });
  assert.deepEqual(cfg.data.datasets.map((d) => d.label), ['Revenue', 'AOV']);
  assert.deepEqual(cfg.data.datasets[1].data, [1, null]);
  assert.deepEqual(cfg.data.labels, ['Sep 2026', 'Oct 2026']);
});

test('x, y and series default from column roles; transform columns are not plotted by default', () => {
  const cfg = toChartConfig(monthly(), { type: 'line' });
  assert.deepEqual(cfg.data.labels, ['Sep 2026', 'Oct 2026', 'Nov 2026']);
  assert.equal(cfg.data.datasets.length, 4);
  const kpi = example('get_report_data', 'ok').response.charts[1].result;
  assert.deepEqual(toChartConfig(kpi, { type: 'bar' }).data.datasets.map((d) => d.label), ['AOV']);
});

test('y-axis ticks use compact column format', () => {
  assert.equal(toChartConfig(monthly(), LINE).options.scales.y.ticks.callback(1234500), 'NT$1.2M');
});

test(`more than ${MAX_POINTS} points → error suggesting a coarser grain`, () => {
  const r = { ...monthly(), columns: monthly().columns.filter((c) => c.name !== 'region'),
    rows: Array.from({ length: MAX_POINTS + 1 }, (_, i) => [`d${i}`, i]) };
  assert.throws(() => toChartConfig(r, { type: 'line' }), (e) =>
    e instanceof ChartDataError && e.code === 'too_many_points' && /coarser/.test(e.message));
});

test('exactly the limit is fine', () => {
  const r = { ...monthly(), columns: monthly().columns.slice(1),
    rows: Array.from({ length: MAX_POINTS }, (_, i) => [String(i), i]) };
  assert.equal(toChartConfig(r, { type: 'bar' }).data.labels.length, MAX_POINTS);
});

test('table and kpi are not chart types', () => {
  assert.throws(() => toChartConfig(monthly(), { type: 'table' }), /not a chart type/);
});
