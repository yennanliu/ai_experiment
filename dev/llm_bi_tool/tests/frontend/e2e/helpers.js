// E2E helpers: seed through the real API, script the fake LLM.
import { expect } from '@playwright/test';

let seq = 0;
export const uniqueName = (base) => `${base} ${Date.now().toString(36)}${++seq}`;

export const CHARTS = {
  line: { id: 'c_line01', title: 'Revenue by region', viz_spec: { type: 'line', x: 'month', y: ['revenue'], series: 'region' },
    query_spec: { metrics: ['revenue'], dimensions: ['region'], time: { grain: 'month', range: 'last_3_months' } } },
  bar: { id: 'c_bar001', title: 'Orders by status', viz_spec: { type: 'bar', x: 'status', y: ['order_count'] },
    query_spec: { metrics: ['order_count'], dimensions: ['status'] } },
  kpi: { id: 'c_kpi001', title: 'Revenue all time', viz_spec: { type: 'kpi' }, query_spec: { metrics: ['revenue'] } },
  table: { id: 'c_tbl001', title: 'Revenue table', viz_spec: { type: 'table' },
    query_spec: { metrics: ['revenue'], dimensions: ['region'] } },
  pie: { id: 'c_pie001', title: 'Revenue share', viz_spec: { type: 'pie', x: 'region', y: ['revenue'] },
    query_spec: { metrics: ['revenue'], dimensions: ['region'] } },
};

export async function createReport(request, name, charts = Object.values(CHARTS)) {
  const res = await request.post('/api/reports', { data: { name, charts, source: 'ui' } });
  expect(res.ok(), await res.text()).toBe(true);
  return res.json();
}

// An LLM action as the backend expects it (every key present, unused ones null).
export function action(intent, message = 'ok', fields = {}) {
  return { intent, message, title: null, report_name: null, chart_id: null, query_spec: null, viz_spec: null,
    options: null, suggestions: null, ...fields };
}

export function qs(metrics, { dimensions = [], grain = null, range = null, filters = [] } = {}) {
  return { metrics, dimensions, time: grain === null && range === null ? null : { grain, range, start: null, end: null },
    filters, sort: [], limit: null, transforms: [] };
}

export async function scriptLlm(request, actions) {
  const res = await request.post('/__e2e/llm-script', { data: { actions } });
  expect(res.ok()).toBe(true);
}

export async function openReport(page, report, cards) {
  await page.goto(`/#/reports/${report.id}`);
  const main = page.getByRole('main');
  await expect(main.getByRole('heading', { level: 1 })).toHaveText(report.name);
  if (cards !== undefined) await expect(main.locator('.chart-card')).toHaveCount(cards);
  return main;
}

export async function sendChat(page, text) {
  const chat = page.getByRole('complementary', { name: 'Chat' });
  await chat.getByLabel('Message').fill(text);
  await chat.getByRole('button', { name: 'Send' }).click();
  await expect(chat.getByLabel('Message')).toBeEnabled();
  return chat;
}
