// F4: full CRUD with buttons (FR-1.7); every save sends base_version.
import { test, expect } from './fixtures.js';
import { loadExample } from '../mock/contract_mock.mjs';

const REPORT = loadExample('get_report', 'ok').response;
const card = (main, id) => main.locator(`.chart-card[data-chart-id="${id}"]`);

async function openReport(page) {
  await page.goto('/#/reports/1');
  const main = page.getByRole('main');
  await expect(main.locator('.chart-card')).toHaveCount(2);
  return main;
}

async function chartMenu(main, id, item) {
  await card(main, id).getByRole('button', { name: 'Chart menu' }).click();
  await card(main, id).getByRole('menuitem', { name: item }).click();
}

const lastPut = (mockApi) => {
  const calls = mockApi.callsTo('put_report');
  expect(calls.length, 'a PUT was sent').toBeGreaterThan(0);
  return calls.at(-1);
};

test('new report', async ({ page, mockApi }) => {
  const created = { ...REPORT, id: 5, name: 'Q4 Sales', version: 1, current_version: 1,
    doc: { spec_format: 1, name: 'Q4 Sales', charts: [] } };
  mockApi.use('post_reports', { status: 201, response: created });
  mockApi.use('get_report_data', { status: 200, response: { report_id: 5, version: 1, charts: [] } });
  await page.goto('/');
  const nav = page.getByRole('navigation', { name: 'Reports' });
  await nav.getByRole('button', { name: 'New report' }).click();
  const dialog = page.getByRole('dialog', { name: 'New report' });
  await dialog.getByLabel('Name').fill('Q4 Sales');
  await dialog.getByRole('button', { name: 'Create' }).click();
  await expect(nav.getByRole('link', { name: 'Q4 Sales' })).toBeVisible();
  expect(mockApi.callsTo('post_reports')[0].body).toEqual({ name: 'Q4 Sales', source: 'ui' });
  await expect(page.getByRole('main').getByRole('heading', { level: 1 })).toHaveText('Q4 Sales');
  expect(await page.evaluate(() => location.hash)).toBe('#/reports/5');
});

test('new report: cancel sends nothing', async ({ page, mockApi }) => {
  await page.goto('/');
  await page.getByRole('button', { name: 'New report' }).click();
  await page.getByRole('dialog', { name: 'New report' }).getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  expect(mockApi.callsTo('post_reports')).toEqual([]);
});

test('new report: name taken shows the error and keeps the dialog open', async ({ page, mockApi }) => {
  mockApi.use('post_reports', 'err_name_taken');
  await page.goto('/');
  await page.getByRole('button', { name: 'New report' }).click();
  const dialog = page.getByRole('dialog', { name: 'New report' });
  await dialog.getByLabel('Name').fill('Sales Overview');
  await dialog.getByRole('button', { name: 'Create' }).click();
  await expect(dialog.getByRole('alert')).toContainText(loadExample('post_reports', 'err_name_taken').response.errors[0].message);
});

test('rename', async ({ page, mockApi }) => {
  const renamed = { ...REPORT, name: 'Sales Overview 2026', version: 4, current_version: 4,
    doc: { ...REPORT.doc, name: 'Sales Overview 2026' } };
  mockApi.use('put_report', { status: 200, response: renamed });
  const main = await openReport(page);
  await main.getByRole('button', { name: 'Rename' }).click();
  const dialog = page.getByRole('dialog', { name: 'Rename report' });
  await expect(dialog.getByLabel('Name')).toHaveValue('Sales Overview');
  await dialog.getByLabel('Name').fill('Sales Overview 2026');
  await dialog.getByRole('button', { name: 'Save' }).click();
  await expect(main.getByRole('heading', { level: 1 })).toHaveText('Sales Overview 2026');
  const put = lastPut(mockApi);
  expect(put.path).toBe('/api/reports/1');
  expect(put.body).toEqual({ base_version: 3, doc: { ...REPORT.doc, name: 'Sales Overview 2026' }, source: 'ui' });
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Sales Overview 2026' })).toBeVisible();
});

test('move chart down', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await chartMenu(main, 'c_7f3a', 'Move down');
  await expect.poll(() => mockApi.callsTo('put_report').length).toBe(1);
  const put = lastPut(mockApi);
  expect(put.body.doc.charts.map((c) => c.id)).toEqual(['c_91b0', 'c_7f3a']);
  expect(put.body.base_version).toBe(3);
});

test('no "Move up" for the first chart, no "Move down" for the last', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await card(main, 'c_7f3a').getByRole('button', { name: 'Chart menu' }).click();
  await expect(card(main, 'c_7f3a').getByRole('menuitem', { name: 'Move up' })).toHaveCount(0);
  await expect(card(main, 'c_7f3a').getByRole('menuitem', { name: 'Move down' })).toBeVisible();
  await card(main, 'c_91b0').getByRole('button', { name: 'Chart menu' }).click();
  await expect(card(main, 'c_91b0').getByRole('menuitem', { name: 'Move down' })).toHaveCount(0);
});

test('remove chart is confirmed', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await chartMenu(main, 'c_91b0', 'Remove chart');
  const dialog = page.getByRole('dialog', { name: 'Remove chart' });
  await expect(dialog).toContainText('Average order value');
  await dialog.getByRole('button', { name: 'Remove' }).click();
  await expect.poll(() => mockApi.callsTo('put_report').length).toBe(1);
  expect(lastPut(mockApi).body.doc.charts.map((c) => c.id)).toEqual(['c_7f3a']);
});

test('remove chart: cancel sends nothing', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await chartMenu(main, 'c_91b0', 'Remove chart');
  await page.getByRole('dialog', { name: 'Remove chart' }).getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  expect(mockApi.callsTo('put_report')).toEqual([]);
});

test('change chart type and title', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await chartMenu(main, 'c_7f3a', 'Edit chart');
  const dialog = page.getByRole('dialog', { name: 'Edit chart' });
  await expect(dialog.getByLabel('Title')).toHaveValue('Revenue by region');
  await dialog.getByLabel('Chart type').selectOption('bar');
  await dialog.getByLabel('Title').fill('Revenue (bar)');
  await dialog.getByRole('button', { name: 'Save' }).click();
  await expect.poll(() => mockApi.callsTo('put_report').length).toBe(1);
  const chart = lastPut(mockApi).body.doc.charts[0];
  expect(chart.viz_spec.type).toBe('bar');
  expect(chart.title).toBe('Revenue (bar)');
});

test('the next edit uses the new base_version', async ({ page, mockApi }) => {
  const v4 = { ...REPORT, version: 4, current_version: 4,
    doc: { ...REPORT.doc, charts: [REPORT.doc.charts[1], REPORT.doc.charts[0]] } };
  mockApi.use('put_report', { status: 200, response: v4 });
  const main = await openReport(page);
  await chartMenu(main, 'c_7f3a', 'Move down');
  await expect(main.locator('.report__meta')).toContainText('Version 4');
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await chartMenu(main, 'c_7f3a', 'Move up');
  await expect.poll(() => mockApi.callsTo('put_report').length).toBe(2);
  expect(lastPut(mockApi).body.base_version).toBe(4);
});

test('conflict: message and reload of the latest version', async ({ page, mockApi }) => {
  mockApi.use('put_report', 'err_version_conflict');
  const main = await openReport(page);
  await chartMenu(main, 'c_7f3a', 'Move down');
  await expect(page.getByRole('alert')).toContainText('This report changed elsewhere');
  await expect.poll(() => mockApi.callsTo('get_report').length).toBe(2);
  await expect(main.locator('.chart-card')).toHaveCount(2);
});

test('delete report is confirmed', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await main.getByRole('button', { name: 'Delete' }).click();
  const dialog = page.getByRole('dialog', { name: 'Delete report' });
  await expect(dialog).toContainText('Sales Overview');
  await dialog.getByRole('button', { name: 'Delete' }).click();
  await expect(page.getByRole('main')).toContainText('Open a report');
  expect(mockApi.callsTo('delete_report')[0].path).toBe('/api/reports/1');
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Sales Overview' })).toHaveCount(0);
});

test('delete: cancel does nothing', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await main.getByRole('button', { name: 'Delete' }).click();
  await page.getByRole('dialog', { name: 'Delete report' }).getByRole('button', { name: 'Cancel' }).click();
  await expect(page.getByRole('dialog')).toHaveCount(0);
  expect(mockApi.callsTo('delete_report')).toEqual([]);
  await expect(main.getByRole('heading', { level: 1 })).toHaveText('Sales Overview');
});

test('Escape cancels delete', async ({ page, mockApi }) => {
  const main = await openReport(page);
  await main.getByRole('button', { name: 'Delete' }).click();
  await expect(page.getByRole('dialog', { name: 'Delete report' })).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(page.getByRole('dialog')).toHaveCount(0);
  expect(mockApi.callsTo('delete_report')).toEqual([]);
});

test('trash lists deleted reports and restores one', async ({ page, mockApi }) => {
  await page.goto('/');
  await page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Trash' }).click();
  const main = page.getByRole('main');
  await expect(main.getByRole('heading', { level: 1 })).toHaveText('Trash');
  const row = main.getByRole('listitem').filter({ hasText: 'Churn (old)' });
  await expect(row).toBeVisible();
  expect(mockApi.callsTo('get_reports').at(-1).query).toEqual({ deleted: 'true' });
  await row.getByRole('button', { name: 'Restore' }).click();
  await expect(main.getByRole('listitem').filter({ hasText: 'Churn (old)' })).toHaveCount(0);
  expect(mockApi.callsTo('post_report_undelete')[0].path).toBe('/api/reports/4/undelete');
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Churn (old)' })).toBeVisible();
});

test('empty trash', async ({ page, mockApi }) => {
  mockApi.use('get_reports', { status: 200, response: { reports: [] } });
  await page.goto('/#/trash');
  await expect(page.getByRole('main')).toContainText('Trash is empty');
});
