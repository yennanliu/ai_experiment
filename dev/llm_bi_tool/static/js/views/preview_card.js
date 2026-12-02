// Preview of a chat change: what changed, the changed charts, and Save / Discard.
// Nothing is saved until the user clicks Save.
import { h } from './dom.js';
import { renderChartCard } from './chart_card.js';
import { renderDetails } from './details_drawer.js';

export function renderPreviewCard(item, { onSave, onDiscard }) {
  const p = item.response.preview;
  const byId = new Map(p.doc.charts.map((c) => [c.id, c]));
  const cards = p.results
    .filter((r) => p.changed_chart_ids.includes(r.chart_id) && byId.has(r.chart_id))
    .map((r) => renderChartCard({ chart: byId.get(r.chart_id), result: r.result, extra: renderDetails(r.result) }));
  let saveBtn;
  let discardBtn;
  const busy = (on) => { saveBtn.disabled = on; discardBtn.disabled = on; };
  saveBtn = h('button', { type: 'button', class: 'btn btn--primary btn--small',
    onclick: async () => { busy(true); try { await onSave(); } finally { busy(false); } } }, 'Save');
  discardBtn = h('button', { type: 'button', class: 'btn btn--small', onclick: onDiscard }, 'Discard');
  const target = p.target_report_id == null ? `New report '${p.doc.name}'` : `Report '${p.doc.name}'`;
  return h('section', { class: 'preview', role: 'region', 'aria-label': 'Preview' },
    h('p', {}, item.text),
    h('p', { class: 'muted preview__target' }, target),
    p.changes.length > 0 && h('ul', { class: 'preview__changes' }, p.changes.map((c) => h('li', {}, c))),
    h('div', { class: 'preview__charts' }, cards),
    item.resolved
      ? h('p', { class: `preview__note preview__note--${item.resolved}`, role: 'status' }, item.note)
      : h('div', { class: 'preview__actions' }, saveBtn, discardBtn));
}
