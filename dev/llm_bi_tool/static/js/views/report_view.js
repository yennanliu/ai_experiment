// Report view: header + every chart of the current version, each rendered independently.
import { h, setChildren } from './dom.js';
import { renderChartCard, renderErrorCard } from './chart_card.js';
import { renderDetails } from './details_drawer.js';
import { describeError } from '../lib/errors.js';
import { showError } from './toast.js';

export function renderWelcome(el) {
  setChildren(el, h('div', { class: 'welcome' },
    h('h1', {}, 'LLM BI'),
    h('p', { class: 'muted' }, 'Open a report from the list, or ask a question in the chat.')));
}

export function renderChartsInto(el, doc, data, { menuFor = () => [], extraFor = () => null } = {}) {
  const byId = new Map((data?.charts ?? []).map((c) => [c.chart_id, c]));
  setChildren(el, doc.charts.map((chart) => {
    const entry = byId.get(chart.id);
    const menuItems = menuFor(chart);
    if (entry?.result) {
      return renderChartCard({ chart, result: entry.result, menuItems,
        extra: h('div', {}, extraFor(chart), renderDetails(entry.result)) });
    }
    const error = entry?.error ?? { errors: [{ code: 'internal_error', message: 'No result for this chart.', suggestions: [] }] };
    return renderErrorCard({ chart, error, menuItems, extra: extraFor(chart) });
  }), doc.charts.length === 0 && h('p', { class: 'empty-result' }, 'This report has no charts yet. Ask in the chat to add one.'));
}

export function createReportView(el, { api, store, toolbar = () => null, menuFor, extraFor,
  afterHeader = () => {} }) {
  let token = 0;
  let report = null;
  let data = null;
  const chartsEl = () => el.querySelector('.report__charts');

  function renderHeader() {
    setChildren(el,
      h('div', { class: 'report__head' },
        h('div', {},
          h('h1', { class: 'report__name' }, report.name),
          h('p', { class: 'muted report__meta' }, `Version ${report.version} · updated ${report.updated_at.slice(0, 10)}`)),
        h('div', { class: 'report__actions' },
          toolbar(report),
          h('button', { type: 'button', class: 'btn', onclick: () => refresh() }, 'Refresh'))),
      report.model_changed && h('p', { class: 'note', role: 'note' },
        'Metric definitions changed since this version was saved. Numbers use the current definitions.'),
      h('div', { class: 'report__panel' }),
      h('div', { class: 'report__charts' }));
    afterHeader(report, el.querySelector('.report__panel'));
  }

  function rerenderHeader() {
    if (!report) return;
    renderHeader();
    if (data) drawCharts(); else renderLoading();
  }

  // Read-only render of an older version, with that version's data (GET …/data?version=N).
  async function showReadOnly(version) {
    const mine = ++token;
    const doc = version.doc;
    setChildren(el,
      h('div', { class: 'report__head' },
        h('div', {},
          h('h1', { class: 'report__name' }, doc.name),
          h('p', { class: 'muted report__meta' }, `Version ${version.version} of ${version.current_version}`))),
      h('div', { class: 'readonly-banner', role: 'status' },
        h('span', {}, `Viewing version ${version.version} (read-only)`),
        h('button', { type: 'button', class: 'btn btn--small', onclick: () => { rerenderHeader(); } },
          'Back to current')),
      version.model_changed && h('p', { class: 'note', role: 'note' },
        'Metric definitions changed since this version was saved. Numbers use the current definitions.'),
      h('div', { class: 'report__charts' }));
    renderLoading();
    try {
      const d = await api.reportData(version.id, { version: version.version });
      if (mine !== token) return;
      renderChartsInto(chartsEl(), doc, d);
    } catch (e) {
      if (mine !== token) return;
      setChildren(chartsEl(), h('p', { class: 'chart-error' }, describeError(e).messages.join(' ')));
      showError(e);
    }
  }

  const renderLoading = () => setChildren(chartsEl(), h('p', { class: 'loading', role: 'status' }, 'Loading charts…'));

  function drawCharts() {
    if (report && data) renderChartsInto(chartsEl(), report.doc, data, { menuFor, extraFor });
  }

  async function refresh() {
    if (!report) return;
    const mine = ++token;
    renderLoading();
    try {
      const d = await api.reportData(report.id);
      if (mine !== token) return;
      data = d;
      drawCharts();
    } catch (e) {
      if (mine !== token) return;
      setChildren(chartsEl(), h('p', { class: 'chart-error' }, describeError(e).messages.join(' ')));
      showError(e);
    }
  }

  async function open(id) {
    const mine = ++token;
    setChildren(el, h('p', { class: 'loading', role: 'status' }, 'Loading report…'));
    try {
      const r = await api.getReport(id);
      if (mine !== token) return;
      show(r);
      await refresh();
    } catch (e) {
      if (mine !== token) return;
      report = null;
      store.set('currentReport', null);
      const d = describeError(e);
      setChildren(el, h('div', { class: 'welcome' }, h('h1', {}, d.title), d.messages.map((m) => h('p', {}, m))));
    }
  }

  // Show a report object (e.g. after a save) without refetching it.
  function show(r) {
    report = r;
    data = null;
    store.set('currentReport', r);
    renderHeader();
  }

  return {
    open, refresh, show, redraw: drawCharts, rerenderHeader, showReadOnly,
    get report() { return report; },
    get data() { return data; },
    close() { token++; report = null; data = null; store.set('currentReport', null); renderWelcome(el); },
  };
}
