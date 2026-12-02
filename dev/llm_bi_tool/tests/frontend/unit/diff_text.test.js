import { test } from 'node:test';
import assert from 'node:assert/strict';
import { diffLine, diffLines, KIND_LABELS } from '../../../static/js/lib/diff_text.js';
import { schema, example, exampleNames } from './contract.js';

const KINDS = schema('diff').properties.changes.items.properties.kind.enum;

test('every diff kind in the contract has a label (meta-test)', () => {
  assert.deepEqual(Object.keys(KIND_LABELS).sort(), [...KINDS].sort());
});

for (const kind of KINDS) {
  test(`${kind} → readable line (the server's text)`, () => {
    const change = { kind, chart_id: kind === 'renamed' || kind === 'description_changed' ? null : 'c_7f3a',
      text: "Chart 'Revenue by region': line → bar" };
    assert.deepEqual(diffLine(change), { kind, label: KIND_LABELS[kind], text: change.text });
  });
}

test('missing text falls back to the kind label (never blank)', () => {
  assert.equal(diffLine({ kind: 'chart_moved', chart_id: 'c_7f3a', text: '' }).text, `${KIND_LABELS.chart_moved} (c_7f3a)`);
  assert.equal(diffLine({ kind: 'mystery', chart_id: null }).text, 'Changed');
});

test('contract diff examples render every change', () => {
  for (const name of exampleNames('get_report_diff')) {
    const ex = example('get_report_diff', name);
    if (ex.status >= 400) continue;
    const lines = diffLines(ex.response);
    assert.deepEqual(lines.map((l) => l.text), ex.response.changes.map((c) => c.text));
  }
});

test('no changes → a single "No differences." line', () => {
  assert.deepEqual(diffLines({ changes: [] }).map((l) => l.text), ['No differences.']);
});
