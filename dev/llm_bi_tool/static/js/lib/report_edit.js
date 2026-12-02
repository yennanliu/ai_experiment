// Pure edits on a report document. Each returns a new doc; inputs are never mutated.

export const VIZ_TYPES = ['line', 'bar', 'pie', 'table', 'kpi'];

function indexOf(doc, chartId) {
  const i = doc.charts.findIndex((c) => c.id === chartId);
  if (i < 0) throw new Error(`no chart ${chartId}`);
  return i;
}

function replaceChart(doc, chartId, fn) {
  const i = indexOf(doc, chartId);
  const charts = doc.charts.slice();
  charts[i] = fn(charts[i]);
  return { ...doc, charts };
}

export function newChartId(existing = [], rand = () => Math.random().toString(36).slice(2, 6)) {
  const taken = new Set(existing);
  for (;;) {
    const id = `c_${rand()}`;
    if (/^c_[a-z0-9]{4,}$/.test(id) && !taken.has(id)) return id;
  }
}

export function renameReport(doc, name) {
  const n = String(name ?? '').trim();
  if (!n) throw new Error('report name is required');
  if (n.length > 200) throw new Error('report name is too long (max 200 characters)');
  return { ...doc, name: n };
}

export function addChart(doc, chart, index = doc.charts.length) {
  const ids = doc.charts.map((c) => c.id);
  const id = chart.id ?? newChartId(ids);
  if (ids.includes(id)) throw new Error(`chart ${id} already exists`);
  const charts = doc.charts.slice();
  charts.splice(index, 0, { id, title: chart.title, query_spec: chart.query_spec, viz_spec: chart.viz_spec });
  return { ...doc, charts };
}

export function removeChart(doc, chartId) {
  const i = indexOf(doc, chartId);
  return { ...doc, charts: doc.charts.filter((_, j) => j !== i) };
}

export function moveChart(doc, chartId, delta) {
  const i = indexOf(doc, chartId);
  const j = i + delta;
  if (j < 0 || j >= doc.charts.length) return doc;
  const charts = doc.charts.slice();
  [charts[i], charts[j]] = [charts[j], charts[i]];
  return { ...doc, charts };
}

export function setVizType(doc, chartId, type) {
  if (!VIZ_TYPES.includes(type)) throw new Error(`unknown chart type ${type}`);
  return replaceChart(doc, chartId, (c) => {
    const { x, y, series, stacked, compare } = c.viz_spec;
    let viz;
    if (type === 'table') viz = { type };
    else if (type === 'kpi') viz = { type, y, compare };
    else if (type === 'pie') viz = { type, x, y };
    else viz = { type, x, y, series, stacked: type === 'bar' ? stacked : undefined };
    for (const k of Object.keys(viz)) if (viz[k] === undefined || viz[k] === null) delete viz[k];
    return { ...c, viz_spec: viz };
  });
}

export function setChartTitle(doc, chartId, title) {
  const t = String(title ?? '').trim();
  if (!t) throw new Error('chart title is required');
  return replaceChart(doc, chartId, (c) => ({ ...c, title: t }));
}
