import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  renameReport, addChart, removeChart, moveChart, setVizType, setChartTitle, newChartId, VIZ_TYPES,
} from '../../../static/js/lib/report_edit.js';
import { example, schema } from './contract.js';

const DOC_SCHEMA = schema('report_doc');
const CHART = schema('chart');
const VIZ = schema('viz_spec');
const ID_PATTERN = new RegExp(schema('common').$defs.chart_id.pattern);
const DOC = example('get_report', 'ok').response.doc;
const THREE = { ...DOC, charts: [...DOC.charts, { id: 'c_2d44', title: 'Top customers',
  query_spec: { metrics: ['revenue'], dimensions: ['region'] }, viz_spec: { type: 'table' } }] };

function deepFreeze(o) {
  if (o && typeof o === 'object') { Object.values(o).forEach(deepFreeze); Object.freeze(o); }
  return o;
}
const frozen = (d = THREE) => deepFreeze(structuredClone(d));
const ids = (doc) => doc.charts.map((c) => c.id);

// Tiny check against contract/schemas/report_doc.json, chart.json and viz_spec.json.
function assertValidDoc(doc) {
  for (const k of DOC_SCHEMA.required) assert.ok(k in doc, `missing ${k}`);
  for (const k of Object.keys(doc)) assert.ok(k in DOC_SCHEMA.properties, `unexpected key ${k}`);
  assert.ok(doc.name.length >= 1 && doc.name.length <= DOC_SCHEMA.properties.name.maxLength);
  const seen = new Set();
  for (const c of doc.charts) {
    assert.deepEqual(Object.keys(c).sort(), [...CHART.required].sort());
    assert.match(c.id, ID_PATTERN);
    assert.ok(!seen.has(c.id), 'chart ids are unique');
    seen.add(c.id);
    assert.ok(c.title.length >= 1);
    assert.ok(c.query_spec.metrics.length >= 1);
    assert.ok(VIZ.properties.type.enum.includes(c.viz_spec.type));
    for (const k of Object.keys(c.viz_spec)) assert.ok(k in VIZ.properties, `unexpected viz key ${k}`);
  }
}

test('VIZ_TYPES matches the contract enum', () => assert.deepEqual(VIZ_TYPES, VIZ.properties.type.enum));

test('rename (keeps spec_format)', () => {
  const d = renameReport(frozen(), '  Q4 Sales ');
  assert.equal(d.name, 'Q4 Sales');
  assert.equal(d.spec_format, 1);
  assertValidDoc(d);
  assert.throws(() => renameReport(frozen(), '   '), /name/);
  assert.throws(() => renameReport(frozen(), 'x'.repeat(201)), /name/);
});

test('add chart (end and at index) with a fresh id', () => {
  const chart = { title: 'Orders', query_spec: { metrics: ['order_count'] }, viz_spec: { type: 'kpi' } };
  const d = addChart(frozen(), chart);
  assert.equal(d.charts.length, 4);
  assert.match(d.charts[3].id, ID_PATTERN);
  assertValidDoc(d);
  assert.deepEqual(ids(addChart(frozen(), { ...chart, id: 'c_new1' }, 0)), ['c_new1', 'c_7f3a', 'c_91b0', 'c_2d44']);
  assert.throws(() => addChart(frozen(), { ...chart, id: 'c_7f3a' }), /already/);
});

test('remove chart', () => {
  const d = removeChart(frozen(), 'c_91b0');
  assert.deepEqual(ids(d), ['c_7f3a', 'c_2d44']);
  assertValidDoc(d);
  assert.throws(() => removeChart(frozen(), 'c_nope'), /no chart/);
});

test('move up / down, no-op at the edges', () => {
  assert.deepEqual(ids(moveChart(frozen(), 'c_7f3a', 1)), ['c_91b0', 'c_7f3a', 'c_2d44']);
  assert.deepEqual(ids(moveChart(frozen(), 'c_2d44', -1)), ['c_7f3a', 'c_2d44', 'c_91b0']);
  assert.deepEqual(ids(moveChart(frozen(), 'c_7f3a', -1)), ids(THREE));
  assert.deepEqual(ids(moveChart(frozen(), 'c_2d44', 1)), ids(THREE));
  assertValidDoc(moveChart(frozen(), 'c_7f3a', 1));
  assert.throws(() => moveChart(frozen(), 'c_nope', 1), /no chart/);
});

test('change viz type keeps the axes that still apply', () => {
  const bar = setVizType(frozen(), 'c_7f3a', 'bar');
  assert.deepEqual(bar.charts[0].viz_spec, { type: 'bar', x: 'month', y: ['revenue'], series: 'region' });
  assertValidDoc(bar);
  assert.equal(setVizType(frozen(), 'c_7f3a', 'pie').charts[0].viz_spec.series, undefined);
  assert.deepEqual(setVizType(frozen(), 'c_7f3a', 'table').charts[0].viz_spec, { type: 'table' });
  assert.deepEqual(setVizType(frozen(), 'c_7f3a', 'kpi').charts[0].viz_spec, { type: 'kpi', y: ['revenue'] });
  assert.deepEqual(setVizType(frozen(), 'c_91b0', 'line').charts[1].viz_spec, { type: 'line' });
  assertValidDoc(setVizType(frozen(), 'c_7f3a', 'kpi'));
  assert.throws(() => setVizType(frozen(), 'c_7f3a', 'donut'), /type/);
});

test('stacked is dropped when leaving bar; compare kept for kpi', () => {
  let d = setVizType(frozen(), 'c_7f3a', 'bar');
  d = { ...d, charts: [{ ...d.charts[0], viz_spec: { ...d.charts[0].viz_spec, stacked: true } }, ...d.charts.slice(1)] };
  assert.equal(setVizType(d, 'c_7f3a', 'line').charts[0].viz_spec.stacked, undefined);
  assert.equal(setVizType(frozen(), 'c_91b0', 'kpi').charts[1].viz_spec.compare, 'period_over_period');
});

test('change title', () => {
  const d = setChartTitle(frozen(), 'c_2d44', 'Best customers');
  assert.equal(d.charts[2].title, 'Best customers');
  assertValidDoc(d);
  assert.throws(() => setChartTitle(frozen(), 'c_2d44', ' '), /title/);
});

test('edits never mutate and share untouched charts', () => {
  const src = frozen();
  const d = setChartTitle(src, 'c_2d44', 'X');
  assert.notEqual(d, src);
  assert.equal(d.charts[0], src.charts[0]);
  assert.equal(src.charts[2].title, 'Top customers');
});

test('newChartId avoids existing ids and matches the contract pattern', () => {
  let n = 0;
  const rand = () => ['7f3a', '7f3a', 'beef'][n++];
  assert.equal(newChartId(['c_7f3a'], rand), 'c_beef');
  assert.match(newChartId([]), ID_PATTERN);
});
