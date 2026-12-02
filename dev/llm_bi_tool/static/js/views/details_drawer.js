// "Details" drawer: interpretation, SQL, metrics used, filters, time range, as-of, row count (FR-2.5).
import { h } from './dom.js';
import { filterText } from '../lib/format.js';

let seq = 0;

export function asOfText(iso) {
  const m = String(iso ?? '').match(/^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})/);
  return m ? `${m[1]} ${m[2]}` : String(iso ?? '');
}

export function renderDetails(result) {
  const id = `details-${++seq}`;
  const copyBtn = h('button', { type: 'button', class: 'btn btn--small', onclick: async () => {
    try {
      await navigator.clipboard.writeText(result.sql);
      copyBtn.textContent = 'Copied';
      setTimeout(() => { copyBtn.textContent = 'Copy SQL'; }, 2000);
    } catch {
      copyBtn.textContent = 'Copy failed';
    }
  } }, 'Copy SQL');

  const filters = result.spec?.filters ?? [];
  const t = result.resolved_time;
  const panel = h('section', { id, class: 'details', role: 'region', 'aria-label': 'Details', hidden: true },
    h('p', { class: 'details__interp' }, result.interpretation),
    h('dl', { class: 'details__facts' },
      h('dt', {}, 'Metrics'),
      h('dd', {}, (result.metrics_used ?? []).length === 0 ? '—' : h('ul', { class: 'details__metrics' },
        result.metrics_used.map((m) => h('li', {}, h('strong', {}, m.name), ` — ${m.description} `, h('code', {}, m.sql))))),
      h('dt', {}, 'Filters'),
      h('dd', {}, filters.length === 0 ? 'Filters: none' : `Filters: ${filters.map(filterText).join('; ')}`),
      h('dt', {}, 'Time range'),
      h('dd', {}, t?.start ? `${t.start} → ${t.end} (end exclusive)${t.grain ? `, by ${t.grain}` : ''}` : 'All time'),
      h('dt', {}, 'Result'),
      h('dd', {}, `${result.row_count} rows${result.truncated ? ' (truncated)' : ''} · As of ${asOfText(result.as_of)}`)),
    h('div', { class: 'details__sql-head' }, h('span', {}, 'SQL'), copyBtn),
    h('pre', { class: 'sql' }, h('code', {}, result.sql)));

  const toggle = h('button', { type: 'button', class: 'btn btn--link', 'aria-expanded': 'false', 'aria-controls': id,
    onclick: () => {
      panel.hidden = !panel.hidden;
      toggle.setAttribute('aria-expanded', String(!panel.hidden));
    } }, 'Details');
  return h('div', { class: 'details-wrap' }, toggle, panel);
}
