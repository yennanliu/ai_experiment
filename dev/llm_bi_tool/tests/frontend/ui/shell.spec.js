import { test, expect } from './fixtures.js';
import { loadExample } from '../mock/contract_mock.mjs';

test('three areas render', async ({ page, mockApi, consoleErrors }) => {
  await page.goto('/');
  await expect(page.getByRole('navigation', { name: 'Reports' })).toBeVisible();
  await expect(page.getByRole('main')).toBeVisible();
  await expect(page.getByRole('complementary', { name: 'Chat' })).toBeVisible();
  expect(consoleErrors).toEqual([]);
});

test('report list is loaded from GET /api/reports', async ({ page, mockApi }) => {
  await page.goto('/');
  const names = loadExample('get_reports', 'ok').response.reports.map((r) => r.name);
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('list').getByRole('link')).toHaveText(names);
  expect(mockApi.callsTo('get_reports')[0].query).toEqual({});
});

test('empty report list shows a hint', async ({ page, mockApi }) => {
  mockApi.use('get_reports', { status: 200, response: { reports: [] } });
  await page.goto('/');
  await expect(page.getByRole('navigation', { name: 'Reports' })).toContainText('No reports yet');
});

test('report list error shows a toast', async ({ page, mockApi }) => {
  mockApi.use('get_reports', { status: 500, response: { status: 'error', errors: [
    { stage: 'store', code: 'execution_error', message: 'app.db is locked.', suggestions: [], path: null }] } });
  await page.goto('/');
  await expect(page.getByRole('alert')).toContainText('app.db is locked.');
});

test('error toast shows every message and the suggestions', async ({ page, mockApi }) => {
  mockApi.use('post_query', 'err_unknown_metric');
  await page.goto('/');
  await page.evaluate(async () => {
    const { createApi } = await import('/js/lib/api.js');
    const { showError } = await import('/js/views/toast.js');
    try { await createApi(fetch).query({ metrics: ['revnue'], dimensions: ['country'] }); } catch (e) { showError(e); }
  });
  const toast = page.getByRole('alert');
  for (const e of loadExample('post_query', 'err_unknown_metric').response.errors) {
    await expect(toast).toContainText(e.message);
    for (const s of e.suggestions) await expect(toast).toContainText(s);
  }
});

test('toast can be dismissed', async ({ page, mockApi }) => {
  mockApi.use('get_reports', { status: 500, response: { status: 'error', errors: [
    { stage: 'store', code: 'execution_error', message: 'locked', suggestions: [], path: null }] } });
  await page.goto('/');
  await page.getByRole('alert').getByRole('button', { name: 'Dismiss' }).click();
  await expect(page.getByRole('alert')).toHaveCount(0);
});

test('clicking a report marks it current', async ({ page, mockApi }) => {
  await page.goto('/');
  const link = page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'My charts' });
  await link.click();
  await expect(link).toHaveAttribute('aria-current', 'page');
  expect(await page.evaluate(() => location.hash)).toBe('#/reports/2');
});
