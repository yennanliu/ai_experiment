import { h, setChildren } from './dom.js';

export function renderReportList(el, { reports, currentId = null, extra = null }) {
  const list = reports.length === 0
    ? h('p', { class: 'muted empty' }, 'No reports yet. Ask in the chat or create one.')
    : h('ul', { class: 'report-list' }, reports.map((r) =>
      h('li', {},
        h('a', { href: `#/reports/${r.id}`, 'aria-current': r.id === currentId ? 'page' : false,
          dataset: { reportId: r.id } }, r.name))));
  setChildren(el, h('h2', { class: 'sidebar__title' }, 'Reports'), list, extra);
}
