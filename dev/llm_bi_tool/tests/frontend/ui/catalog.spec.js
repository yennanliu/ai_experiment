// F7: metric catalog (FR-2.2). Any metric and its definition in ≤ 2 clicks.
import { test, expect } from './fixtures.js';
import { loadExample } from '../mock/contract_mock.mjs';

const CAT = loadExample('get_metrics', 'ok').response;

async function openCatalog(page) {
  await page.goto('/');
  await page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Metric catalog' }).click();
  const main = page.getByRole('main');
  await expect(main.getByRole('heading', { level: 1 })).toHaveText('Metric catalog');
  return main;
}

const item = (main, name) => main.locator(`.catalog-item[data-name="${name}"]`);

test('lists every metric and dimension with description and SQL (1 click)', async ({ page, mockApi }) => {
  const main = await openCatalog(page);
  expect(mockApi.callsTo('get_metrics')).toHaveLength(1);
  const metrics = main.getByRole('region', { name: 'Metrics' });
  const dims = main.getByRole('region', { name: 'Dimensions' });
  await expect(metrics.locator('.catalog-item')).toHaveCount(CAT.metrics.length);
  await expect(dims.locator('.catalog-item')).toHaveCount(CAT.dimensions.length);
  for (const m of CAT.metrics) {
    await expect(item(main, m.name)).toContainText(m.description);
    await expect(item(main, m.name).locator('code')).toHaveText(m.sql);
  }
  for (const d of CAT.dimensions) await expect(item(main, d.name)).toContainText(d.description);
  await expect(item(main, 'revenue')).toContainText('sales');
  await expect(item(main, 'region')).toContainText('East, North, South, West');
  await expect(main).toContainText(`Model version ${CAT.model_version}`);
});

test('search filters the list', async ({ page, mockApi }) => {
  const main = await openCatalog(page);
  await main.getByLabel('Search metrics and dimensions').fill('sales');
  await expect(main.locator('.catalog-item')).toHaveCount(1);
  await expect(item(main, 'revenue')).toBeVisible();
  await main.getByLabel('Search metrics and dimensions').fill('nothing like this');
  await expect(main.locator('.catalog-item')).toHaveCount(0);
  await expect(main).toContainText("Nothing matches 'nothing like this'.");
});

test('unavailable items are greyed out with the reason', async ({ page, mockApi }) => {
  const main = await openCatalog(page);
  const d = item(main, 'discount_total');
  await expect(d).toHaveClass(/catalog-item--unavailable/);
  await expect(d).toContainText('Unavailable: column orders.discount not found in data source');
  await expect(d.getByRole('button', { name: /Ask/ })).toHaveCount(0);
});

test('clicking a metric pre-fills the chat', async ({ page, mockApi }) => {
  const main = await openCatalog(page);
  await item(main, 'revenue').getByRole('button', { name: 'Ask about revenue' }).click();
  const input = page.getByRole('complementary', { name: 'Chat' }).getByLabel('Message');
  await expect(input).toHaveValue('Show me revenue ');
  await expect(input).toBeFocused();
  expect(mockApi.callsTo('post_chat')).toEqual([]);
});

test('catalog link is marked current; error shows a toast', async ({ page, mockApi }) => {
  mockApi.use('get_metrics', { status: 500, response: { status: 'error', errors: [
    { stage: 'execute', code: 'internal_error', message: 'Boom.', suggestions: [], path: null }] } });
  await page.goto('/#/catalog');
  await expect(page.getByRole('link', { name: 'Metric catalog' })).toHaveAttribute('aria-current', 'page');
  await expect(page.getByRole('alert')).toContainText('Boom.');
});
