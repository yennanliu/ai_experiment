// Metric catalog (FR-2.2): every metric and dimension with its definition, searchable.
import { h, setChildren } from './dom.js';
import { filterCatalog } from '../lib/catalog.js';
import { showError } from './toast.js';

const FORMAT_LABELS = { currency: 'Currency', integer: 'Count', number: 'Number', percent: 'Percent' };

function entry(x, { kind, onAsk }) {
  const off = x.available === false;
  return h('article', { class: `catalog-item${off ? ' catalog-item--unavailable' : ''}`, dataset: { name: x.name },
    'aria-disabled': off ? 'true' : null },
  h('div', { class: 'catalog-item__head' },
    h('h3', { class: 'catalog-item__name' }, x.name),
    kind === 'metric' && x.format && h('span', { class: 'badge' }, FORMAT_LABELS[x.format] ?? x.format),
    !off && kind === 'metric' && h('button', { type: 'button', class: 'btn btn--small', 'aria-label': `Ask about ${x.name}`,
      onclick: () => onAsk(x) }, 'Ask')),
  h('p', {}, x.description),
  x.aliases?.length > 0 && h('p', { class: 'muted' }, `Also called: ${x.aliases.join(', ')}`),
  kind === 'dimension' && x.values?.length > 0 && h('p', { class: 'muted' }, `Values: ${x.values.join(', ')}`),
  h('pre', { class: 'sql' }, h('code', {}, x.sql)),
  h('p', { class: 'muted catalog-item__table' }, `Table: ${x.table}`),
  off && h('p', { class: 'catalog-item__reason' }, `Unavailable: ${x.unavailable_reason ?? 'not in the data source'}`));
}

export async function renderCatalog(el, { api, onAsk }) {
  setChildren(el, h('h1', {}, 'Metric catalog'), h('p', { class: 'loading', role: 'status' }, 'Loading…'));
  let catalog;
  try {
    catalog = await api.metrics();
  } catch (e) {
    showError(e);
    setChildren(el, h('h1', {}, 'Metric catalog'), h('p', { class: 'chart-error' }, "Couldn't load the catalog."));
    return;
  }
  const results = h('div', { class: 'catalog__results' });
  const search = h('input', { id: 'catalog-search', type: 'search', class: 'catalog__search', autocomplete: 'off',
    placeholder: 'revenue, region, orders…', oninput: () => draw(search.value) });

  function draw(q) {
    const { metrics, dimensions } = filterCatalog(catalog, q);
    if (q.trim() && metrics.length + dimensions.length === 0) {
      setChildren(results, h('p', { class: 'empty-result' }, `Nothing matches '${q.trim()}'.`));
      return;
    }
    setChildren(results,
      h('section', { role: 'region', 'aria-label': 'Metrics' }, h('h2', {}, `Metrics (${metrics.length})`),
        h('div', { class: 'catalog__grid' }, metrics.map((m) => entry(m, { kind: 'metric', onAsk })))),
      h('section', { role: 'region', 'aria-label': 'Dimensions' }, h('h2', {}, `Dimensions (${dimensions.length})`),
        h('div', { class: 'catalog__grid' }, dimensions.map((d) => entry(d, { kind: 'dimension', onAsk })))));
  }

  setChildren(el,
    h('div', { class: 'catalog__head' }, h('h1', {}, 'Metric catalog'),
      h('span', { class: 'muted' }, `Model version ${catalog.model_version}`)),
    h('div', { class: 'field' }, h('label', { for: 'catalog-search' }, 'Search metrics and dimensions'), search),
    results);
  draw('');
}
