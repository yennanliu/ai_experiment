// F7: keyboard and screen-reader basics.
import { test, expect } from './fixtures.js';

async function tabUntil(page, predicate, max = 60, key = 'Tab') {
  for (let i = 0; i < max; i++) {
    await page.keyboard.press(key);
    if (await page.evaluate(predicate)) return true;
  }
  return false;
}

test('keyboard reaches the chat input', async ({ page, mockApi }) => {
  await page.goto('/#/reports/1');
  await expect(page.getByRole('main').locator('.chart-card')).toHaveCount(2);
  expect(await tabUntil(page, () => document.activeElement?.id === 'chat-input')).toBe(true);
});

test('keyboard reaches Save on a preview and Enter saves', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'create_chart_preview');
  await page.goto('/#/reports/1');
  await expect(page.getByRole('main').locator('.chart-card')).toHaveCount(2);
  const input = page.getByRole('complementary', { name: 'Chat' }).getByLabel('Message');
  await input.fill('add revenue by region');
  await input.press('Enter');
  await expect(page.getByRole('region', { name: 'Preview' })).toBeVisible();
  await input.focus();
  expect(await tabUntil(page, () => document.activeElement?.textContent === 'Save', 40, 'Shift+Tab')).toBe(true);
  await page.keyboard.press('Enter');
  await expect.poll(() => mockApi.callsTo('put_report').length).toBe(1);
});

test('dialogs trap focus, close on Esc and return focus', async ({ page, mockApi }) => {
  await page.goto('/#/reports/1');
  const rename = page.getByRole('main').getByRole('button', { name: 'Rename' });
  await rename.click();
  const dialog = page.getByRole('dialog', { name: 'Rename report' });
  await expect(dialog.getByLabel('Name')).toBeFocused();
  for (let i = 0; i < 6; i++) {
    await page.keyboard.press('Tab');
    expect(await dialog.evaluate((d) => d.contains(document.activeElement))).toBe(true);
  }
  await page.keyboard.press('Escape');
  await expect(dialog).toHaveCount(0);
  await expect(rename).toBeFocused();
  expect(mockApi.callsTo('put_report')).toEqual([]);
});

test('every button and link has an accessible name', async ({ page, mockApi }) => {
  mockApi.use('post_chat', ['create_chart_preview', 'clarify']);
  await page.goto('/#/reports/1');
  await expect(page.getByRole('main').locator('.chart-card')).toHaveCount(2);
  await page.getByRole('main').getByRole('button', { name: 'History' }).click();
  const input = page.getByRole('complementary', { name: 'Chat' }).getByLabel('Message');
  for (const t of ['add a chart', 'show sales']) {
    await input.fill(t);
    await input.press('Enter');
    await expect(input).toBeEnabled();
  }
  const unnamed = await page.evaluate(() => [...document.querySelectorAll('button, a, input, textarea, select')]
    .filter((el) => el.offsetParent !== null)
    .filter((el) => {
      const name = el.getAttribute('aria-label') || el.labels?.[0]?.textContent || el.textContent || el.title;
      return !name || !name.trim();
    }).map((el) => el.outerHTML.slice(0, 80)));
  expect(unnamed).toEqual([]);
});

test('landmarks: reports navigation, main, chat', async ({ page, mockApi }) => {
  await page.goto('/');
  await expect(page.getByRole('navigation', { name: 'Reports' })).toBeVisible();
  await expect(page.getByRole('main')).toBeVisible();
  await expect(page.getByRole('complementary', { name: 'Chat' })).toBeVisible();
  await expect(page.getByRole('log', { name: 'Conversation' })).toBeAttached();
});
