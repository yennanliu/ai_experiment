// F2: every post_query contract example renders the right element.
import { test, expect } from './fixtures.js';
import { cases, loadExample } from '../mock/contract_mock.mjs';

// The viz each example is drawn with (POST /api/query carries no viz_spec).
const VIZ = {
  ok_monthly_revenue_by_region: [{ type: 'line', x: 'month', y: ['revenue'], series: 'region' }, 'canvas'],
  ok_with_warnings: [{ type: 'bar', x: 'month', y: ['revenue'], series: 'region' }, 'canvas'],
  ok_single_number: [{ type: 'kpi' }, 'kpi'],
  ok_truncated: [{ type: 'table' }, 'table'],
  ok_empty: [{ type: 'line', x: 'month', y: ['revenue'], series: 'region' }, 'empty'],
};
const ERRORS = cases('post_query').filter((c) => c.startsWith('err_'));

async function render(page, mockApi, name, viz) {
  mockApi.use('post_query', name);
  await page.goto('/');
  const spec = loadExample('post_query', name).request.body.spec;
  await page.evaluate(async ({ spec, viz }) => {
    const { createApi } = await import('/js/lib/api.js');
    const { renderChartCard, renderErrorCard } = await import('/js/views/chart_card.js');
    const host = document.getElementById('canvas');
    host.replaceChildren();
    const chart = { id: 'c_test', title: 'Test chart', viz_spec: viz };
    try {
      host.append(renderChartCard({ chart, result: await createApi(fetch).query(spec) }));
    } catch (error) {
      host.append(renderErrorCard({ chart, error }));
    }
  }, { spec, viz });
  return page.locator('#canvas .chart-card');
}

test('every post_query example is covered', () => {
  expect([...Object.keys(VIZ), ...ERRORS].sort()).toEqual(cases('post_query'));
});

for (const [name, [viz, kind]] of Object.entries(VIZ)) {
  test(`${name} renders a ${kind}`, async ({ page, mockApi, consoleErrors }) => {
    const card = await render(page, mockApi, name, viz);
    await expect(card.getByRole('heading', { name: 'Test chart' })).toBeVisible();
    const loc = { canvas: card.locator('canvas'), kpi: card.locator('.kpi'), table: card.locator('table'),
      empty: card.locator('.empty-result') };
    for (const [k, l] of Object.entries(loc)) await expect(l).toHaveCount(k === kind ? 1 : 0);
    expect(consoleErrors).toEqual([]);
  });
}

test('line chart draws one dataset per series with gaps for missing values', async ({ page, mockApi }) => {
  const card = await render(page, mockApi, 'ok_monthly_revenue_by_region', VIZ.ok_monthly_revenue_by_region[0]);
  const canvas = card.locator('canvas');
  await expect.poll(() => canvas.evaluate((c) => window.Chart.getChart(c)?.data.datasets.map((d) => d.label)))
    .toEqual(['North', 'South', 'East', '(unknown)']);
  expect(await canvas.evaluate((c) => window.Chart.getChart(c).data.datasets[3].data)).toEqual([null, 3100, null]);
});

test('KPI tile shows the formatted value', async ({ page, mockApi }) => {
  const card = await render(page, mockApi, 'ok_single_number', { type: 'kpi' });
  await expect(card.locator('.kpi__value')).toHaveText('412');
  await expect(card.locator('.kpi__label')).toHaveText('Order count');
  await expect(card.locator('.kpi__change')).toHaveCount(0);
});

test('KPI tile with period-over-period shows the change', async ({ page, mockApi }) => {
  const kpi = loadExample('get_report_data', 'ok').response.charts[1].result;
  mockApi.use('post_query', { status: 200, response: kpi });
  await page.goto('/');
  await page.evaluate(async (viz) => {
    const { createApi } = await import('/js/lib/api.js');
    const { renderChartCard } = await import('/js/views/chart_card.js');
    const r = await createApi(fetch).query({ metrics: ['aov'] });
    document.getElementById('canvas').replaceChildren(renderChartCard({ chart: { id: 'c_k', title: 'AOV', viz_spec: viz }, result: r }));
  }, { type: 'kpi', compare: 'period_over_period' });
  await expect(page.locator('.kpi__value')).toHaveText('NT$1,285');
  await expect(page.locator('.kpi__change')).toContainText('+4.2%');
  await expect(page.locator('.kpi__change')).toContainText('AOV vs previous month');
  await expect(page.locator('.kpi__change')).toHaveClass(/kpi__change--up/);
});

test('table shows formatted rows', async ({ page, mockApi }) => {
  const card = await render(page, mockApi, 'ok_truncated', { type: 'table' });
  await expect(card.locator('thead th')).toHaveText(['Day', 'Revenue']);
  await expect(card.locator('tbody tr')).toHaveCount(3);
  await expect(card.locator('tbody tr').nth(1).locator('td')).toHaveText(['2026-01-02', 'NT$6,411']);
});

test('empty result says no data, never zero', async ({ page, mockApi }) => {
  const card = await render(page, mockApi, 'ok_empty', VIZ.ok_empty[0]);
  await expect(card.locator('.empty-result')).toHaveText('No data for 2026-09-01 to 2026-11-30 with these filters.');
  await expect(card).not.toContainText('NT$0');
});

test('truncated result shows the "showing first N rows" note', async ({ page, mockApi }) => {
  const card = await render(page, mockApi, 'ok_truncated', { type: 'table' });
  await expect(card.locator('.truncated-note')).toHaveText('Showing the first 3 of 334 rows.');
  await expect(card.locator('.badge--warning')).toHaveCount(0);
});

test('warnings render as badges', async ({ page, mockApi }) => {
  const card = await render(page, mockApi, 'ok_with_warnings', VIZ.ok_with_warnings[0]);
  const badges = card.locator('.badge--warning');
  await expect(badges).toHaveCount(2);
  await expect(badges.nth(0)).toContainText('1 value of Revenue is missing');
  await expect(badges.nth(1)).toContainText('adds up to 1,021,370');
});

for (const name of ERRORS) {
  test(`${name} renders an error card`, async ({ page, mockApi }) => {
    const card = await render(page, mockApi, name, { type: 'table' });
    const ex = loadExample('post_query', name).response;
    await expect(card).toHaveClass(/chart-card--error/);
    for (const e of ex.errors) {
      await expect(card).toContainText(e.message);
      for (const s of e.suggestions) await expect(card).toContainText(s);
    }
    await expect(card.locator('canvas')).toHaveCount(0);
  });
}

test('chart menu shows only when it has items', async ({ page, mockApi }) => {
  const card = await render(page, mockApi, 'ok_single_number', { type: 'kpi' });
  await expect(card.getByRole('button', { name: 'Chart menu' })).toHaveCount(0);
  await page.evaluate(async () => {
    const { renderChartCard } = await import('/js/views/chart_card.js');
    document.getElementById('canvas').replaceChildren(renderChartCard({
      chart: { id: 'c_m', title: 'M', viz_spec: { type: 'table' } },
      result: { columns: [], rows: [], row_count: 0, warnings: [], resolved_time: null },
      menuItems: [{ label: 'Hello', onSelect: () => { window.__picked = true; } }] }));
  });
  await page.getByRole('button', { name: 'Chart menu' }).click();
  await page.getByRole('menuitem', { name: 'Hello' }).click();
  expect(await page.evaluate(() => window.__picked)).toBe(true);
});
