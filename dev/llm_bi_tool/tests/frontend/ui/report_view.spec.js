// F3: open a report and show all its charts with full transparency (FR-2.5).
import { test, expect } from './fixtures.js';
import { loadExample } from '../mock/contract_mock.mjs';

const REPORT = loadExample('get_report', 'ok').response;
const DATA = loadExample('get_report_data', 'ok').response;
const card = (main, id) => main.locator(`.chart-card[data-chart-id="${id}"]`);

async function openReport(page, id = 1) {
  await page.goto(`/#/reports/${id}`);
  return page.getByRole('main');
}

test('opening a report fetches the doc, then the data', async ({ page, mockApi, consoleErrors }) => {
  const main = await openReport(page);
  await expect(main.getByRole('heading', { level: 1 })).toHaveText('Sales Overview');
  await expect(main.locator('.chart-card')).toHaveCount(2);
  const order = mockApi.calls.map((c) => c.endpoint).filter((e) => e.startsWith('get_report'));
  expect(order.filter((e) => e !== 'get_reports').slice(0, 2)).toEqual(['get_report', 'get_report_data']);
  expect(mockApi.callsTo('get_report')[0].path).toBe('/api/reports/1');
  expect(consoleErrors).toEqual([]);
});

test('charts render in document order', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await expect(main.locator('.chart-card__title')).toHaveText(REPORT.doc.charts.map((c) => c.title));
  await expect(card(main, 'c_7f3a').locator('canvas')).toHaveCount(1);
  await expect(card(main, 'c_91b0').locator('.kpi')).toHaveCount(1);
});

test('clicking a report in the sidebar opens it', async ({ page, mockApi }) => {
  const doc = { spec_format: 1, name: 'My charts', charts: [] };
  mockApi.use('get_report', { status: 200, response: { ...REPORT, id: 2, name: 'My charts', version: 1, current_version: 1, doc } },
    { path: '/api/reports/2' });
  mockApi.use('get_report_data', { status: 200, response: { report_id: 2, version: 1, charts: [] } }, { path: '/api/reports/2/data' });
  await page.goto('/');
  await page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'My charts' }).click();
  const main = page.getByRole('main');
  await expect(main.getByRole('heading', { level: 1 })).toHaveText('My charts');
  await expect(main).toContainText('This report has no charts yet');
});

test('one failing chart shows an error card for that chart only', async ({ page, mockApi }) => {
  mockApi.use('get_report_data', 'ok_one_chart_failing');
  const main = await openReport(page);
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await expect(main.locator('.chart-card--error')).toHaveCount(1);
  await expect(card(main, 'c_91b0')).toHaveClass(/chart-card--error/);
  await expect(card(main, 'c_91b0')).toContainText("Metric 'aov' is unavailable");
  await expect(card(main, 'c_7f3a').locator('canvas')).toHaveCount(1);
});

test('details drawer shows interpretation, SQL, metrics, filters, time, as-of, row count', async ({ page, mockApi }) => {
  const main = await openReport(page);
  const c = card(main, 'c_7f3a');
  const result = DATA.charts[0].result;
  await c.getByRole('button', { name: 'Details' }).click();
  const details = c.getByRole('region', { name: 'Details' });
  await expect(details).toBeVisible();
  await expect(details).toContainText(result.interpretation);
  const sql = details.locator('pre code');
  await expect(sql).toHaveText(result.sql);
  await expect(sql).toHaveCSS('font-family', /monospace/);
  await expect(details).toContainText('revenue');
  await expect(details).toContainText(result.metrics_used[0].description);
  await expect(details).toContainText(result.metrics_used[0].sql);
  await expect(details).toContainText('Filters: none');
  await expect(details).toContainText('2026-09-01 → 2026-12-01');
  await expect(details).toContainText('As of 2026-12-02 10:00');
  await expect(details).toContainText(`${result.row_count} rows`);
});

test('details drawer lists the filters that were applied', async ({ page, mockApi }) => {
  mockApi.use('post_query', 'ok_empty');
  await page.goto('/');
  await page.evaluate(async () => {
    const { createApi } = await import('/js/lib/api.js');
    const { renderChartCard } = await import('/js/views/chart_card.js');
    const { renderDetails } = await import('/js/views/details_drawer.js');
    const r = await createApi(fetch).query({ metrics: ['revenue'] });
    document.getElementById('canvas').replaceChildren(renderChartCard({
      chart: { id: 'c_x', title: 'X', viz_spec: { type: 'table' } }, result: r, extra: renderDetails(r) }));
  });
  await page.getByRole('button', { name: 'Details' }).click();
  await expect(page.getByRole('region', { name: 'Details' })).toContainText('region = West');
});

test('Copy SQL copies the SQL', async ({ page, mockApi, context }) => {
  await context.grantPermissions(['clipboard-read', 'clipboard-write']);
  const main = await openReport(page);
  const c = card(main, 'c_7f3a');
  await c.getByRole('button', { name: 'Details' }).click();
  await c.getByRole('button', { name: 'Copy SQL' }).click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(DATA.charts[0].result.sql);
  await expect(c.getByRole('button', { name: 'Copied' })).toBeVisible();
});

test('model-changed note', async ({ page, mockApi }) => {
  mockApi.use('get_report', 'ok_model_changed');
  const main = await openReport(page);
  await expect(main.getByRole('note')).toContainText('Metric definitions changed since this version was saved');
});

test('no model-changed note normally', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await expect(main.getByRole('note')).toHaveCount(0);
});

test('loading state while waiting', async ({ page, mockApi }) => {
  await page.addInitScript(() => {
    const realFetch = window.fetch;
    window.__release = null;
    window.fetch = (url, init) => (String(url).includes('/data')
      ? new Promise((res) => { window.__release = () => res(realFetch(url, init)); })
      : realFetch(url, init));
  });
  const main = await openReport(page);
  await expect(main.getByRole('status').filter({ hasText: 'Loading' })).toBeVisible();
  await expect(main.locator('.chart-card')).toHaveCount(0);
  await page.waitForFunction(() => window.__release !== null);
  await page.evaluate(() => window.__release());
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await expect(main.getByRole('status').filter({ hasText: 'Loading' })).toHaveCount(0);
});

test('refresh re-runs /data only', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await expect(main.locator('.chart-card')).toHaveCount(2);
  mockApi.use('get_report_data', 'ok_one_chart_failing');
  await main.getByRole('button', { name: 'Refresh' }).click();
  await expect(main.locator('.chart-card--error')).toHaveCount(1);
  expect(mockApi.callsTo('get_report_data')).toHaveLength(2);
  expect(mockApi.callsTo('get_report')).toHaveLength(1);
});

test('unknown report shows the error', async ({ page, mockApi }) => {
  mockApi.use('get_report', 'err_not_found');
  const main = await openReport(page, 99);
  await expect(main).toContainText(loadExample('get_report', 'err_not_found').response.errors[0].message);
  expect(mockApi.callsTo('get_report_data')).toEqual([]);
});

test('a /data error keeps the header and shows a toast', async ({ page, mockApi }) => {
  mockApi.use('get_report_data', 'err_not_found');
  const main = await openReport(page);
  await expect(main.getByRole('heading', { level: 1 })).toHaveText('Sales Overview');
  await expect(page.getByRole('alert')).toContainText('Report 99 not found.');
});

test('welcome screen when no report is open', async ({ page, mockApi }) => {
  await page.goto('/');
  await expect(page.getByRole('main')).toContainText('Open a report');
});

test('no stray "false"/"null" text nodes', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await expect(main.locator('.chart-card')).toHaveCount(2);
  for (const area of [main, page.getByRole('navigation', { name: 'Reports' })]) {
    const text = await area.evaluate((el) => [...el.querySelectorAll('*')].flatMap((n) => [...n.childNodes])
      .filter((n) => n.nodeType === 3).map((n) => n.textContent.trim()));
    for (const bad of ['false', 'null', 'undefined']) expect(text).not.toContain(bad);
  }
});
