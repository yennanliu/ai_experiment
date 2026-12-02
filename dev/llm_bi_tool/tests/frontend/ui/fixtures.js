// Playwright fixtures: a contract-backed mock API and a console-error collector.
import { test as base, expect } from '@playwright/test';
import { MockRouter } from '../mock/contract_mock.mjs';

// Chromium logs every 4xx/5xx response as "Failed to load resource"; tests serve error
// examples on purpose, so those lines are not app errors.
const NETWORK_NOISE = 'Failed to load resource';

export const test = base.extend({
  mockApi: async ({ page }, use) => {
    const router = new MockRouter();
    await page.route('**/api/**', async (route) => {
      const req = route.request();
      const url = new URL(req.url());
      let body = req.postData();
      try { body = body ? JSON.parse(body) : null; } catch { /* leave as text */ }
      const res = router.handle(req.method(), url.pathname, Object.fromEntries(url.searchParams), body);
      const headers = { 'Content-Type': res.contentType };
      if (res.contentType.startsWith('text/csv')) headers['Content-Disposition'] = 'attachment; filename="chart.csv"';
      await route.fulfill({ status: res.status, headers, body: res.body });
    });
    await use(router);
    router.assertAllMatched();
  },

  consoleErrors: async ({ page }, use) => {
    const errors = [];
    page.on('console', (m) => { if (m.type() === 'error' && !m.text().includes(NETWORK_NOISE)) errors.push(m.text()); });
    page.on('pageerror', (e) => errors.push(String(e)));
    await use(errors);
  },
});

export { expect };
