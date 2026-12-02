// Query result + viz spec → Chart.js config. Pure.
import { columnsOf, formatValue } from './format.js';

export const MAX_POINTS = 1000;
export const UNKNOWN_COLOR = '#9aa1ad';
export const PALETTE = ['#2f6fde', '#e0702b', '#2a9d6f', '#b9459c', '#c9a227', '#5b5fc7', '#3aa0b8', '#d1495b'];
const CHART_TYPES = ['line', 'bar', 'pie'];

export class ChartDataError extends Error {
  constructor(code, message) {
    super(message);
    this.name = 'ChartDataError';
    this.code = code;
  }
}

const isUnknown = (v) => v === '(unknown)' || v === null || v === undefined;

export function toChartConfig(result, viz) {
  if (!CHART_TYPES.includes(viz.type)) throw new Error(`not a chart type: ${viz.type}`);
  const cols = columnsOf(result);
  const idx = (name) => cols.findIndex((c) => c.name === name);
  const timeCol = cols.find((c) => c.role === 'time');
  const dims = cols.filter((c) => c.role === 'dimension');
  const xName = viz.x ?? (timeCol ?? dims[0])?.name;
  const yNames = viz.y?.length ? viz.y : cols.filter((c) => c.role === 'metric').map((c) => c.name);
  const seriesName = viz.series ?? (viz.type !== 'pie' && timeCol && xName === timeCol.name && yNames.length === 1
    ? dims[0]?.name ?? null : null);
  const xi = idx(xName);
  const xCol = cols[xi] ?? {};
  const yCols = yNames.map((n) => cols[idx(n)] ?? { name: n });

  const points = result.rows.length * (seriesName ? 1 : yNames.length);
  if (points > MAX_POINTS) {
    throw new ChartDataError('too_many_points',
      `Too many points to chart (${points.toLocaleString('en-US')} > ${MAX_POINTS}). Try a coarser time grain or fewer groups.`);
  }

  const xKeys = [...new Set(result.rows.map((r) => r[xi]))];
  const labels = xKeys.map((k) => (xCol.type === 'date' ? formatValue(k, xCol) : String(k ?? '(unknown)')));

  let datasets;
  if (viz.type === 'pie') {
    const yi = idx(yNames[0]);
    datasets = [{ label: yCols[0].label ?? yNames[0], data: result.rows.map((r) => r[yi] ?? null),
      backgroundColor: xKeys.map((k, i) => (isUnknown(k) ? UNKNOWN_COLOR : PALETTE[i % PALETTE.length])) }];
  } else if (seriesName) {
    const si = idx(seriesName);
    const yi = idx(yNames[0]);
    const bySeries = new Map();
    for (const row of result.rows) {
      if (!bySeries.has(row[si])) bySeries.set(row[si], new Map());
      bySeries.get(row[si]).set(row[xi], row[yi]);
    }
    datasets = [...bySeries.entries()].map(([s, values], i) => {
      const color = isUnknown(s) ? UNKNOWN_COLOR : PALETTE[i % PALETTE.length];
      return { label: String(s ?? '(unknown)'), data: xKeys.map((x) => values.get(x) ?? null),
        borderColor: color, backgroundColor: color };
    });
  } else {
    datasets = yNames.map((n, i) => {
      const yi = idx(n);
      const color = PALETTE[i % PALETTE.length];
      const bg = viz.type === 'bar' && yNames.length === 1 ? xKeys.map((k) => (isUnknown(k) ? UNKNOWN_COLOR : color)) : color;
      return { label: yCols[i].label ?? n, data: result.rows.map((r) => r[yi] ?? null), borderColor: color, backgroundColor: bg };
    });
  }

  const options = {
    responsive: true, maintainAspectRatio: false, animation: false, spanGaps: false,
    plugins: { legend: { display: viz.type === 'pie' || datasets.length > 1 } },
  };
  if (viz.type !== 'pie') {
    options.scales = {
      x: { stacked: !!viz.stacked },
      y: { stacked: !!viz.stacked, beginAtZero: viz.type === 'bar',
        ticks: { callback: (v) => formatValue(v, yCols[0], { compact: true }) } },
    };
  }
  return { type: viz.type, data: { labels, datasets }, options };
}
