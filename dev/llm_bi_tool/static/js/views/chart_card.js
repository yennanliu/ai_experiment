// A chart card: title, warning badges, ⋯ menu, and a body (chart / KPI / table / empty / error).
import { h } from './dom.js';
import { toChartConfig, ChartDataError } from '../lib/chart_config.js';
import { warningText, describeError } from '../lib/errors.js';
import { renderTable } from './table.js';
import { renderKpiTile } from './kpi_tile.js';

function header(chart, menuItems = []) {
  let toggle;
  const menu = h('div', { class: 'menu', hidden: true, role: 'menu' },
    menuItems.map((it) => h('button', { type: 'button', role: 'menuitem', class: 'menu__item',
      onclick: () => { menu.hidden = true; toggle.setAttribute('aria-expanded', 'false'); it.onSelect(); } },
    it.label)));
  toggle = h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Chart menu',
    'aria-haspopup': 'menu', 'aria-expanded': 'false',
    onclick: () => {
      menu.hidden = !menu.hidden;
      toggle.setAttribute('aria-expanded', String(!menu.hidden));
    } }, '⋯');
  return h('div', { class: 'chart-card__head' },
    h('h3', { class: 'chart-card__title' }, chart.title),
    menuItems.length > 0 && h('div', { class: 'chart-card__menu' }, toggle, menu));
}

function emptyText(result) {
  const w = result.warnings?.find((x) => x.code === 'empty_result');
  if (w?.message) return w.message;
  const t = result.resolved_time;
  return t?.start ? `No data for ${t.start} to ${t.end} with these filters.` : 'No data with these filters.';
}

function body(result, viz) {
  if (result.rows.length === 0) return h('p', { class: 'empty-result' }, emptyText(result));
  if (viz.type === 'kpi') return renderKpiTile(result, viz);
  if (viz.type === 'table') return renderTable(result);
  let config;
  try {
    config = toChartConfig(result, viz);
  } catch (e) {
    if (e instanceof ChartDataError) return h('div', {}, h('p', { class: 'chart-error' }, e.message), renderTable(result));
    throw e;
  }
  const canvas = h('canvas', { role: 'img', 'aria-label': `${viz.type} chart` });
  // Chart.js sizes itself from the parent, so draw once the card is in the DOM.
  queueMicrotask(() => new window.Chart(canvas, config));
  return h('div', { class: 'chart-wrap' }, canvas);
}

export function renderChartCard({ chart, result, menuItems = [], extra = null }) {
  const viz = chart.viz_spec ?? { type: 'table' };
  const warnings = (result.warnings ?? []).filter((w) => w.code !== 'empty_result' && w.code !== 'truncated');
  const truncated = result.warnings?.find((w) => w.code === 'truncated');
  return h('section', { class: 'chart-card', dataset: { chartId: chart.id }, 'aria-label': chart.title },
    header(chart, menuItems),
    warnings.length > 0 && h('div', { class: 'badges' }, warnings.map((w) =>
      h('span', { class: 'badge badge--warning', title: w.code }, `⚠ ${warningText(w)}`))),
    body(result, viz),
    result.truncated && h('p', { class: 'truncated-note muted' },
      truncated?.message ?? `Showing first ${result.rows.length} rows`),
    extra);
}

export function renderErrorCard({ chart, error, menuItems = [], extra = null }) {
  const d = describeError(error);
  return h('section', { class: 'chart-card chart-card--error', dataset: { chartId: chart.id }, 'aria-label': chart.title },
    header(chart, menuItems),
    h('div', { class: 'chart-error', role: 'status' },
      h('strong', {}, d.title),
      d.messages.map((m) => h('p', {}, m)),
      d.suggestions.length > 0 && h('p', { class: 'muted' }, 'Try: ', d.suggestions.map((s) => h('span', { class: 'chip' }, s)))),
    extra);
}
