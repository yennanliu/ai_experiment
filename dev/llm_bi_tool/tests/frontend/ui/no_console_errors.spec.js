// F7: no page or flow logs a console error.
import { test, expect } from './fixtures.js';

const FLOWS = {
  home: async (page) => { await page.goto('/'); await expect(page.getByRole('main')).toContainText('LLM BI'); },
  report: async (page) => {
    await page.goto('/#/reports/1');
    await expect(page.getByRole('main').locator('.chart-card')).toHaveCount(2);
    await page.getByRole('main').getByRole('button', { name: 'Details' }).first().click();
  },
  'one failing chart': async (page, mockApi) => {
    mockApi.use('get_report_data', 'ok_one_chart_failing');
    await page.goto('/#/reports/1');
    await expect(page.getByRole('main').locator('.chart-card--error')).toHaveCount(1);
  },
  history: async (page) => {
    await page.goto('/#/reports/1');
    const main = page.getByRole('main');
    await main.getByRole('button', { name: 'History' }).click();
    const panel = main.getByRole('region', { name: 'Version history' });
    await panel.getByRole('checkbox').first().check();
    await panel.getByRole('checkbox').last().check();
    await panel.getByRole('button', { name: 'Compare' }).click();
    await expect(panel.getByRole('region', { name: 'Changes' })).toBeVisible();
    await panel.getByRole('button', { name: 'View' }).last().click();
    await expect(main.locator('.chart-card')).toHaveCount(1);
  },
  trash: async (page) => {
    await page.goto('/#/trash');
    await expect(page.getByRole('main').getByRole('heading', { level: 1 })).toHaveText('Trash');
  },
  catalog: async (page) => {
    await page.goto('/#/catalog');
    await expect(page.getByRole('main').locator('.catalog-item').first()).toBeVisible();
  },
  'chat preview + save': async (page, mockApi) => {
    mockApi.use('post_chat', 'create_chart_preview');
    await page.goto('/#/reports/1');
    await expect(page.getByRole('main').locator('.chart-card')).toHaveCount(2);
    const input = page.getByRole('complementary', { name: 'Chat' }).getByLabel('Message');
    await input.fill('add revenue by region');
    await input.press('Enter');
    await page.getByRole('region', { name: 'Preview' }).getByRole('button', { name: 'Save' }).click();
    await expect(page.getByRole('region', { name: 'Preview' })).toContainText('Saved');
  },
  'chat error': async (page, mockApi) => {
    mockApi.use('post_chat', 'err_llm_unavailable');
    await page.goto('/');
    const input = page.getByRole('complementary', { name: 'Chat' }).getByLabel('Message');
    await input.fill('monthly revenue');
    await input.press('Enter');
    await expect(page.locator('.chat-msg--error')).toBeVisible();
  },
};

for (const [name, run] of Object.entries(FLOWS)) {
  test(`no console errors: ${name}`, async ({ page, mockApi, consoleErrors }) => {
    await run(page, mockApi);
    expect(consoleErrors).toEqual([]);
  });
}
