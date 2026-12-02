// F7: CSV export of one chart (FR-2.6).
import { test, expect } from './fixtures.js';
import { loadExample } from '../mock/contract_mock.mjs';

test('Download CSV requests …/charts/{chart_id}/csv and downloads it', async ({ page, mockApi }) => {
  await page.goto('/#/reports/1');
  const card = page.getByRole('main').locator('.chart-card[data-chart-id="c_7f3a"]');
  await card.getByRole('button', { name: 'Chart menu' }).click();
  const [download] = await Promise.all([
    page.waitForEvent('download'),
    card.getByRole('menuitem', { name: 'Download CSV' }).click(),
  ]);
  expect(mockApi.callsTo('get_chart_csv').at(-1).path).toBe('/api/reports/1/charts/c_7f3a/csv');
  const fs = await import('node:fs/promises');
  expect(await fs.readFile(await download.path(), 'utf8')).toBe(loadExample('get_chart_csv', 'ok').response);
});

test('read-only versions and previews have no CSV item', async ({ page, mockApi }) => {
  await page.goto('/#/reports/1');
  const main = page.getByRole('main');
  await main.getByRole('button', { name: 'History' }).click();
  await main.getByRole('region', { name: 'Version history' }).getByRole('button', { name: 'View' }).last().click();
  await expect(main.getByRole('status').filter({ hasText: 'Viewing version' })).toBeVisible();
  await expect(main.getByRole('button', { name: 'Chart menu' })).toHaveCount(0);
});

test('CSV error → toast', async ({ page, mockApi }) => {
  mockApi.use('get_chart_csv', 'err_chart_not_found');
  await page.goto('/#/reports/1');
  const card = page.getByRole('main').locator('.chart-card[data-chart-id="c_7f3a"]');
  await card.getByRole('button', { name: 'Chart menu' }).click();
  await card.getByRole('menuitem', { name: 'Download CSV' }).click();
  await expect(page.getByRole('alert')).toContainText(loadExample('get_chart_csv', 'err_chart_not_found').response.errors[0].message);
});
