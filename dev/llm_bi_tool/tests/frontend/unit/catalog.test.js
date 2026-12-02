import { test } from 'node:test';
import assert from 'node:assert/strict';
import { filterCatalog } from '../../../static/js/lib/catalog.js';
import { example } from './contract.js';

const CAT = example('get_metrics', 'ok').response;

test('empty query keeps everything', () => {
  const r = filterCatalog(CAT, '');
  assert.equal(r.metrics.length, CAT.metrics.length);
  assert.equal(r.dimensions.length, CAT.dimensions.length);
});

test('matches name, description and aliases, case-insensitive', () => {
  assert.deepEqual(filterCatalog(CAT, 'SALES').metrics.map((m) => m.name), ['revenue']);
  assert.deepEqual(filterCatalog(CAT, 'average').metrics.map((m) => m.name), ['aov']);
  assert.deepEqual(filterCatalog(CAT, 'region').dimensions.map((d) => d.name), ['region']);
});

test('every word must match', () => {
  assert.deepEqual(filterCatalog(CAT, 'paid orders number').metrics.map((m) => m.name), ['order_count']);
});

test('no match → empty lists', () => {
  const r = filterCatalog(CAT, 'zzz');
  assert.deepEqual([r.metrics, r.dimensions], [[], []]);
});

test('available items come first, order otherwise kept', () => {
  const names = filterCatalog(CAT, '').metrics.map((m) => m.name);
  assert.equal(names.at(-1), 'discount_total');
  assert.deepEqual(names.slice(0, 3), ['revenue', 'order_count', 'aov']);
});
