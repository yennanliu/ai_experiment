import { test, expect } from './fixtures.js';

test('page loads with title and no console errors', async ({ page, mockApi, consoleErrors }) => {
  await page.goto('/');
  await expect(page).toHaveTitle('LLM BI');
  await page.waitForLoadState('networkidle');
  expect(consoleErrors).toEqual([]);
});

test('Chart.js is vendored and loaded', async ({ page, mockApi }) => {
  await page.goto('/');
  expect(await page.evaluate(() => typeof window.Chart)).toBe('function');
});
