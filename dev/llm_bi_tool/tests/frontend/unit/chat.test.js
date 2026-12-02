import { test } from 'node:test';
import assert from 'node:assert/strict';
import {
  buildChatRequest, initialChatState, chatReducer, kindOf, MAX_HISTORY,
} from '../../../static/js/lib/chat.js';
import { describeError } from '../../../static/js/lib/errors.js';
import { example, exampleNames } from './contract.js';

const REPORT = example('get_report', 'ok').response;

// Every post_chat success example maps to one UI kind.
const EXPECTED_KIND = {
  ask_metric: 'answer',
  clarify: 'clarify',
  create_chart_preview: 'preview',
  create_report_preview: 'preview',
  delete_needs_confirm: 'confirm',
  list: 'reports',
  open: 'open',
  unsupported: 'suggestions',
  update_chart_preview: 'preview',
};

test('every post_chat example has an expected UI kind (meta-test)', () => {
  const ok = exampleNames('post_chat').filter((n) => example('post_chat', n).status < 400);
  assert.deepEqual(ok.sort(), Object.keys(EXPECTED_KIND).sort());
});

for (const [name, kind] of Object.entries(EXPECTED_KIND)) {
  test(`${name} → ${kind}`, () => {
    const res = example('post_chat', name).response;
    assert.equal(kindOf(res), kind);
    let s = chatReducer(initialChatState(), { type: 'send', text: 'hi' });
    assert.equal(s.pending, true);
    s = chatReducer(s, { type: 'response', response: res });
    assert.equal(s.pending, false);
    const last = s.items.at(-1);
    assert.equal(last.role, 'assistant');
    assert.equal(last.kind, kind);
    assert.equal(last.text, res.message);
    assert.equal(last.response, res);
    assert.equal(last.resolved, null);
  });
}

for (const name of ['err_llm_unavailable', 'err_unknown_metric_after_repair']) {
  test(`${name} → error item with the server's message and suggestions`, () => {
    const ex = example('post_chat', name);
    let s = chatReducer(initialChatState(), { type: 'send', text: 'x' });
    s = chatReducer(s, { type: 'error', error: describeError(ex.response) });
    const last = s.items.at(-1);
    assert.equal(s.pending, false);
    assert.equal(last.kind, 'error');
    assert.ok(last.text.includes(ex.response.errors[0].message));
    assert.deepEqual(last.suggestions, ex.response.errors[0].suggestions);
  });
}

test('send adds a user item; ids are unique', () => {
  let s = chatReducer(initialChatState(), { type: 'send', text: 'a' });
  s = chatReducer(s, { type: 'response', response: { intent: 'open', message: 'ok', open_report_id: 1 } });
  s = chatReducer(s, { type: 'send', text: 'b' });
  assert.deepEqual(s.items.map((i) => [i.role, i.text]), [['user', 'a'], ['assistant', 'ok'], ['user', 'b']]);
  assert.equal(new Set(s.items.map((i) => i.id)).size, 3);
});

test('resolve marks one item and leaves the others', () => {
  let s = chatReducer(initialChatState(), { type: 'send', text: 'a' });
  s = chatReducer(s, { type: 'response', response: example('post_chat', 'create_chart_preview').response });
  const id = s.items.at(-1).id;
  const next = chatReducer(s, { type: 'resolve', id, outcome: 'saved' });
  assert.equal(next.items.at(-1).resolved, 'saved');
  assert.equal(next.items[0].resolved, null);
  assert.equal(s.items.at(-1).resolved, null, 'reducer is pure');
});

test('request without an open report: text only', () => {
  assert.deepEqual(buildChatRequest('how many orders last week?', {}), { text: 'how many orders last week?' });
});

test('request with an open report and chart: context + history (matches update_chart_preview)', () => {
  const ex = example('post_chat', 'update_chart_preview').request.body;
  const body = buildChatRequest(ex.text, { report: REPORT, chartId: 'c_7f3a', history: ex.history });
  assert.deepEqual(body, ex);
});

test('request with an open report, no chart: chart_id null; empty history left out', () => {
  const ex = example('post_chat', 'create_chart_preview').request.body;
  const body = buildChatRequest(ex.text, { report: REPORT, history: [] });
  assert.deepEqual(body, { text: ex.text, context: ex.context });
});

test('history is capped at MAX_HISTORY turns and holds only role + text', () => {
  const history = Array.from({ length: 30 }, (_, i) => ({ role: i % 2 ? 'assistant' : 'user', text: `t${i}`, extra: 1 }));
  const body = buildChatRequest('x', { history });
  assert.equal(body.history.length, MAX_HISTORY);
  assert.deepEqual(body.history.at(-1), { role: 'assistant', text: 't29' });
});

test('text is trimmed', () => {
  assert.equal(buildChatRequest('  hi  ', {}).text, 'hi');
});
