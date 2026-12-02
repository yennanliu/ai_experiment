import { test } from 'node:test';
import assert from 'node:assert/strict';
import { formatValue, formatCompact, formatDate, columnsOf, NULL_TEXT } from '../../../static/js/lib/format.js';
import { example } from './contract.js';

const cur = { format: 'currency' };

test('NULL renders as an em dash, never 0', () => {
  assert.equal(NULL_TEXT, '—');
  for (const col of [cur, { format: 'percent' }, { format: 'integer' }, { format: null }]) {
    assert.equal(formatValue(null, col), '—');
    assert.equal(formatValue(undefined, col), '—');
  }
});

test('zero is a real zero', () => {
  assert.equal(formatValue(0, { format: 'integer' }), '0');
  assert.equal(formatValue(0, cur), 'NT$0');
});

test('currency (TWD, from the semantic layer descriptions)', () => {
  assert.equal(formatValue(1234500, cur), 'NT$1,234,500');
  assert.equal(formatValue(1284.6, cur), 'NT$1,285');
  assert.equal(formatValue(12.345, cur), 'NT$12.35');
  assert.equal(formatValue(-500, cur), '-NT$500');
});

test('percent (fractions)', () => {
  assert.equal(formatValue(0.042, { format: 'percent' }), '4.2%');
  assert.equal(formatValue(1.5, { format: 'percent' }), '150.0%');
  assert.equal(formatValue(-0.1, { format: 'percent' }), '-10.0%');
});

test('integer and number', () => {
  assert.equal(formatValue(412, { format: 'integer' }), '412');
  assert.equal(formatValue(1240.6, { format: 'integer' }), '1,241');
  assert.equal(formatValue(3.14159, { format: 'number' }), '3.14');
  assert.equal(formatValue(2, { format: null }), '2');
});

test('strings pass through', () => {
  assert.equal(formatValue('(unknown)', { type: 'string' }), '(unknown)');
});

test('large numbers compact', () => {
  assert.equal(formatCompact(1234500), '1.2M');
  assert.equal(formatCompact(987000), '987K');
  assert.equal(formatCompact(2500000000), '2.5B');
  assert.equal(formatCompact(950), '950');
  assert.equal(formatCompact(-1500), '-1.5K');
  assert.equal(formatCompact(null), '—');
  assert.equal(formatValue(1234500, cur, { compact: true }), 'NT$1.2M');
});

test('dates by grain', () => {
  assert.equal(formatDate('2026-09-01', 'month'), 'Sep 2026');
  assert.equal(formatDate('2026-06-15', 'day'), '2026-06-15');
  assert.equal(formatDate('2026-06-01', 'week'), 'Wk of 2026-06-01');
  assert.equal(formatDate('2026-04-01', 'quarter'), 'Q2 2026');
  assert.equal(formatDate('2026-10-01', 'quarter'), 'Q4 2026');
  assert.equal(formatDate('2026-01-01', 'year'), '2026');
  assert.equal(formatDate('2026-06-01T00:00:00', 'month'), 'Jun 2026');
  assert.equal(formatDate('2026-06-01', null), '2026-06-01');
  assert.equal(formatDate(null, 'month'), '—');
});

test('columnsOf gives time columns the grain from resolved_time', () => {
  const r = example('post_query', 'ok_monthly_revenue_by_region').response;
  const cols = columnsOf(r);
  assert.equal(cols[0].grain, 'month');
  assert.equal(cols[1].grain, undefined);
  assert.equal(formatValue('2026-09-01', cols[0]), 'Sep 2026');
});

test('filterText for each op', async () => {
  const { filterText } = await import('../../../static/js/lib/format.js');
  assert.equal(filterText({ field: 'region', op: '=', values: ['North'] }), 'region = North');
  assert.equal(filterText({ field: 'region', op: 'in', values: ['N', 'S'] }), 'region in (N, S)');
  assert.equal(filterText({ field: 'amount', op: 'between', values: [1, 5] }), 'amount between 1 and 5');
  assert.equal(filterText({ field: 'region', op: 'is null' }), 'region is empty');
});
