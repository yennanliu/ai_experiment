import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createStore, initialState } from '../../../static/js/lib/state.js';

test('initial state has the app keys', () => {
  const s = initialState();
  assert.deepEqual(s, { reports: [], currentReport: null, currentChartId: null, chatHistory: [] });
});

test('get / set', () => {
  const store = createStore();
  store.set('currentChartId', 'c_1');
  assert.equal(store.get('currentChartId'), 'c_1');
  assert.equal(store.get().currentChartId, 'c_1');
});

test('subscribe gets key changes only for its key', () => {
  const store = createStore();
  const seen = [];
  store.subscribe('currentReport', (v, prev) => seen.push([v, prev]));
  store.set('currentChartId', 'x');
  store.set('currentReport', { id: 1 });
  assert.deepEqual(seen, [[{ id: 1 }, null]]);
});

test('subscribe to all keys and unsubscribe', () => {
  const store = createStore();
  const seen = [];
  const off = store.subscribe((key, v) => seen.push(key));
  store.set('reports', [1]);
  off();
  store.set('reports', [2]);
  assert.deepEqual(seen, ['reports']);
});

test('setting the same value does not notify', () => {
  const store = createStore();
  let n = 0;
  store.subscribe('currentChartId', () => n++);
  store.set('currentChartId', null);
  assert.equal(n, 0);
});

test('unknown keys are rejected', () => {
  assert.throws(() => createStore().set('nope', 1), /unknown state key/);
});

test('addChatTurn appends immutably and keeps the last 20', () => {
  const store = createStore();
  const before = store.get('chatHistory');
  store.addChatTurn({ role: 'user', text: 'hi' });
  assert.notEqual(store.get('chatHistory'), before);
  for (let i = 0; i < 30; i++) store.addChatTurn({ role: 'user', text: String(i) });
  assert.equal(store.get('chatHistory').length, 20);
  assert.equal(store.get('chatHistory').at(-1).text, '29');
});

test('set with an object merges several keys and notifies each once', () => {
  const store = createStore();
  const seen = [];
  store.subscribe((key) => seen.push(key));
  store.set({ currentReport: { id: 2 }, currentChartId: 'c_9' });
  assert.deepEqual(seen.sort(), ['currentChartId', 'currentReport']);
});
