// E2E against the real backend: reports, charts, editing, history, trash, catalog, CSV.
import { test, expect } from '../ui/fixtures.js';
import { CHARTS, createReport, openReport, uniqueName } from './helpers.js';

test.afterEach(async ({ consoleErrors }) => {
  expect(consoleErrors, 'no console errors').toEqual([]);
});

test('app loads; the sidebar lists reports from the API', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Listed'), [CHARTS.kpi]);
  await page.goto('/');
  await expect(page.getByRole('main')).toContainText('LLM BI');
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: r.name })).toBeVisible();
});

test('every chart type renders from real data', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('All types'));
  const main = await openReport(page, r, 5);
  await expect(main.locator('.chart-card--error')).toHaveCount(0);
  await expect(main.locator('.chart-card canvas')).toHaveCount(3); // line, bar, pie
  await expect(main.locator('.chart-card .kpi')).toHaveCount(1);
  await expect(main.locator('.chart-card table')).toHaveCount(1);
  const line = main.locator('.chart-card[data-chart-id="c_line01"]');
  await line.getByRole('button', { name: 'Details' }).click();
  await expect(line.locator('pre.sql')).toContainText('SELECT');
  await expect(line.getByRole('region', { name: 'Details' })).toContainText('by month');
});

test('Refresh re-runs the charts', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Refresh'), [CHARTS.table]);
  const main = await openReport(page, r, 1);
  const data = page.waitForResponse((res) => res.url().includes(`/api/reports/${r.id}/data`));
  await main.getByRole('button', { name: 'Refresh' }).click();
  expect((await data).status()).toBe(200);
  await expect(main.locator('.chart-card table')).toHaveCount(1);
});

test('new report from the UI is stored', async ({ page, request }) => {
  const name = uniqueName('From UI');
  await page.goto('/');
  await page.getByRole('navigation', { name: 'Reports' }).getByRole('button', { name: 'New report' }).click();
  const dialog = page.getByRole('dialog', { name: 'New report' });
  await dialog.getByLabel('Name').fill(name);
  await dialog.getByRole('button', { name: 'Create' }).click();
  await expect(page.getByRole('main').getByRole('heading', { level: 1 })).toHaveText(name);
  await expect(page.getByRole('main')).toContainText('no charts yet');
  const { reports } = await (await request.get('/api/reports')).json();
  expect(reports.map((x) => x.name)).toContain(name);
});

test('a taken name is reported in the dialog', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Taken'), []);
  await page.goto('/');
  await page.getByRole('navigation', { name: 'Reports' }).getByRole('button', { name: 'New report' }).click();
  const dialog = page.getByRole('dialog', { name: 'New report' });
  await dialog.getByLabel('Name').fill(r.name);
  await dialog.getByRole('button', { name: 'Create' }).click();
  await expect(dialog.getByRole('alert')).toBeVisible();
  await dialog.getByRole('button', { name: 'Cancel' }).click();
});

test('edit with buttons → versions → history: compare, view, restore', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Editing'), [CHARTS.line, CHARTS.bar]);
  const main = await openReport(page, r, 2);
  const meta = main.locator('.report__meta');
  await expect(meta).toContainText('Version 1');

  // v2: rename
  const newName = `${r.name} renamed`;
  await main.getByRole('button', { name: 'Rename' }).click();
  await page.getByRole('dialog', { name: 'Rename report' }).getByLabel('Name').fill(newName);
  await page.getByRole('dialog', { name: 'Rename report' }).getByRole('button', { name: 'Save' }).click();
  await expect(main.getByRole('heading', { level: 1 })).toHaveText(newName);
  await expect(meta).toContainText('Version 2');

  // v3: line → bar
  const line = main.locator('.chart-card[data-chart-id="c_line01"]');
  await line.getByRole('button', { name: 'Chart menu' }).click();
  await line.getByRole('menuitem', { name: 'Edit chart' }).click();
  const edit = page.getByRole('dialog', { name: 'Edit chart' });
  await edit.getByLabel('Chart type').selectOption('bar');
  await edit.getByRole('button', { name: 'Save' }).click();
  await expect(meta).toContainText('Version 3');

  // v4: move down
  await main.locator('.chart-card[data-chart-id="c_line01"]').getByRole('button', { name: 'Chart menu' }).click();
  await main.locator('.chart-card[data-chart-id="c_line01"]').getByRole('menuitem', { name: 'Move down' }).click();
  await expect(meta).toContainText('Version 4');
  await expect(main.locator('.chart-card__title')).toHaveText([CHARTS.bar.title, CHARTS.line.title]);

  // v5: remove
  const bar = main.locator('.chart-card[data-chart-id="c_bar001"]');
  await bar.getByRole('button', { name: 'Chart menu' }).click();
  await bar.getByRole('menuitem', { name: 'Remove chart' }).click();
  await page.getByRole('dialog', { name: 'Remove chart' }).getByRole('button', { name: 'Remove' }).click();
  await expect(meta).toContainText('Version 5');
  await expect(main.locator('.chart-card')).toHaveCount(1);

  // history
  await main.getByRole('button', { name: 'History' }).click();
  const panel = main.getByRole('region', { name: 'Version history' });
  await expect(panel.getByRole('listitem')).toHaveCount(5);
  const item = (v) => panel.getByRole('listitem').filter({ has: page.getByText(`v${v}`, { exact: true }) });
  await item(1).getByRole('checkbox').check();
  await item(5).getByRole('checkbox').check();
  await panel.getByRole('button', { name: 'Compare' }).click();
  const diff = panel.getByRole('region', { name: 'Changes' });
  await expect(diff).toContainText('v1 → v5');
  expect(await diff.getByRole('listitem').count()).toBeGreaterThanOrEqual(2);

  await item(1).getByRole('button', { name: 'View' }).click();
  await expect(main.getByRole('status').filter({ hasText: 'Viewing version 1' })).toBeVisible();
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await expect(main.locator('.chart-card--error')).toHaveCount(0);
  await main.getByRole('button', { name: 'Back to current' }).click();
  await expect(main.locator('.chart-card')).toHaveCount(1);

  await panel.getByRole('listitem').filter({ has: page.getByText('v1', { exact: true }) })
    .getByRole('button', { name: 'Restore' }).click();
  await page.getByRole('dialog', { name: 'Restore version' }).getByRole('button', { name: 'Restore' }).click();
  await expect(meta).toContainText('Version 6');
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await expect(main.getByRole('heading', { level: 1 })).toHaveText(r.name);
});

test('a change made elsewhere → conflict message, then the latest version', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Conflict'), [CHARTS.kpi]);
  const main = await openReport(page, r, 1);
  const res = await request.put(`/api/reports/${r.id}`, { data: { base_version: 1, source: 'ui',
    doc: { ...r.doc, name: `${r.name} elsewhere` } } });
  expect(res.ok()).toBe(true);
  await main.getByRole('button', { name: 'Rename' }).click();
  await page.getByRole('dialog', { name: 'Rename report' }).getByLabel('Name').fill(`${r.name} here`);
  await page.getByRole('dialog', { name: 'Rename report' }).getByRole('button', { name: 'Save' }).click();
  await expect(page.getByRole('alert')).toContainText('This report changed elsewhere');
  await expect(main.getByRole('heading', { level: 1 })).toHaveText(`${r.name} elsewhere`);
  await expect(main.locator('.report__meta')).toContainText('Version 2');
});

test('delete → trash → restore', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Binned'), [CHARTS.kpi]);
  const main = await openReport(page, r, 1);
  await main.getByRole('button', { name: 'Delete' }).click();
  await page.getByRole('dialog', { name: 'Delete report' }).getByRole('button', { name: 'Delete' }).click();
  const nav = page.getByRole('navigation', { name: 'Reports' });
  await expect(nav.getByRole('link', { name: r.name })).toHaveCount(0);
  await nav.getByRole('link', { name: 'Trash', exact: true }).click();
  const row = main.getByRole('listitem').filter({ hasText: r.name });
  await row.getByRole('button', { name: 'Restore' }).click();
  await expect(nav.getByRole('link', { name: r.name })).toBeVisible();
});

test('catalog shows the real semantic model', async ({ page, request }) => {
  const cat = await (await request.get('/api/metrics')).json();
  await page.goto('/#/catalog');
  const main = page.getByRole('main');
  await expect(main.getByRole('region', { name: 'Metrics' }).locator('.catalog-item')).toHaveCount(cat.metrics.length);
  await expect(main.getByRole('region', { name: 'Dimensions' }).locator('.catalog-item')).toHaveCount(cat.dimensions.length);
  await expect(main).toContainText(`Model version ${cat.model_version}`);
  await main.getByLabel('Search metrics and dimensions').fill('revenue');
  await expect(main.locator('.catalog-item[data-name="revenue"]')).toBeVisible();
});

test('CSV download matches the API', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('CSV'), [CHARTS.table]);
  const main = await openReport(page, r, 1);
  const card = main.locator('.chart-card[data-chart-id="c_tbl001"]');
  await card.getByRole('button', { name: 'Chart menu' }).click();
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    card.getByRole('menuitem', { name: 'Download CSV' }).click(),
  ]);
  const fs = await import('node:fs/promises');
  const text = await fs.readFile(await download.path(), 'utf8');
  const api = await (await request.get(`/api/reports/${r.id}/charts/c_tbl001/csv`)).text();
  expect(text).toBe(api);
  expect(text.split('\n')[0].toLowerCase()).toContain('region');
});
