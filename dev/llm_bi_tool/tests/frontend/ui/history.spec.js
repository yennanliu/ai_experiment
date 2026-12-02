// F5: see, compare and restore versions (FR-1.9).
import { test, expect } from './fixtures.js';
import { loadExample } from '../mock/contract_mock.mjs';

const VERSIONS = loadExample('get_report_versions', 'ok').response.versions;

async function openHistory(page) {
  await page.goto('/#/reports/1');
  const main = page.getByRole('main');
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await main.getByRole('button', { name: 'History' }).click();
  const panel = main.getByRole('region', { name: 'Version history' });
  await expect(panel).toBeVisible();
  return { main, panel };
}

const item = (panel, v) => panel.getByRole('listitem').filter({ has: panel.page().getByText(`v${v}`, { exact: true }) });

test('lists versions with source, summary, time and prompt', async ({ page, mockApi }) => {
  const { panel } = await openHistory(page);
  expect(mockApi.callsTo('get_report_versions')[0].path).toBe('/api/reports/1/versions');
  await expect(panel.getByRole('listitem')).toHaveCount(3);
  for (const v of VERSIONS) {
    const li = item(panel, v.version);
    await expect(li).toContainText(v.change_summary);
    await expect(li).toContainText(v.created_at.slice(0, 10));
    await expect(li.locator('.source-icon')).toHaveAttribute('data-source', v.source);
  }
  await expect(item(panel, 3)).toContainText('“make the revenue chart a line chart”');
  await expect(item(panel, 2)).not.toContainText('“');
  await expect(item(panel, 3)).toContainText('current');
});

test('source icons have accessible names', async ({ page, mockApi }) => {
  const { panel } = await openHistory(page);
  await expect(item(panel, 3).locator('.source-icon')).toHaveAttribute('aria-label', 'Changed by chat');
  await expect(item(panel, 2).locator('.source-icon')).toHaveAttribute('aria-label', 'Changed in the editor');
});

test('model-changed versions are marked', async ({ page, mockApi }) => {
  const { panel } = await openHistory(page);
  await expect(item(panel, 1)).toContainText('Definitions changed');
  await expect(item(panel, 2)).not.toContainText('Definitions changed');
});

test('select two versions → diff', async ({ page, mockApi }) => {
  const { panel } = await openHistory(page);
  const compare = panel.getByRole('button', { name: 'Compare' });
  await expect(compare).toBeDisabled();
  await item(panel, 1).getByRole('checkbox').check();
  await expect(compare).toBeDisabled();
  await item(panel, 3).getByRole('checkbox').check();
  await compare.click();
  const diff = panel.getByRole('region', { name: 'Changes' });
  await expect(diff).toContainText('v1 → v3');
  expect(mockApi.callsTo('get_report_diff').at(-1).query).toEqual({ from: '1', to: '3' });
  const changes = loadExample('get_report_diff', 'ok').response.changes;
  await expect(diff.getByRole('listitem')).toHaveCount(changes.length);
  for (const c of changes) await expect(diff).toContainText(c.text);
});

test('only two versions can be selected', async ({ page, mockApi }) => {
  const { panel } = await openHistory(page);
  await item(panel, 1).getByRole('checkbox').check();
  await item(panel, 2).getByRole('checkbox').check();
  await expect(item(panel, 3).getByRole('checkbox')).toBeDisabled();
});

test('View shows a read-only render of that version', async ({ page, mockApi }) => {
  const { main, panel } = await openHistory(page);
  await item(panel, 1).getByRole('button', { name: 'View' }).click();
  await expect(main.getByRole('status').filter({ hasText: 'Viewing version 1' })).toBeVisible();
  expect(mockApi.callsTo('get_report_version').at(-1).path).toBe('/api/reports/1/versions/1');
  await expect(main.locator('.chart-card')).toHaveCount(1);
  await expect(main.locator('.chart-card__title')).toHaveText(['Revenue by region']);
  expect(mockApi.callsTo('get_report_data').at(-1).query).toEqual({ version: '1' });
  await expect(main.getByRole('button', { name: 'Chart menu' })).toHaveCount(0);
  await expect(main.getByRole('button', { name: 'Rename' })).toHaveCount(0);
  await main.getByRole('button', { name: 'Back to current' }).click();
  await expect(main.locator('.chart-card')).toHaveCount(2);
  await expect(main.getByRole('button', { name: 'Rename' })).toBeVisible();
});

test('Restore → POST restore with base_version → report reloads at the new version', async ({ page, mockApi }) => {
  const { main, panel } = await openHistory(page);
  await item(panel, 1).getByRole('button', { name: 'Restore' }).click();
  await page.getByRole('dialog', { name: 'Restore version' }).getByRole('button', { name: 'Restore' }).click();
  await expect(main.locator('.report__meta')).toContainText('Version 4');
  const call = mockApi.callsTo('post_report_version_restore')[0];
  expect(call.path).toBe('/api/reports/1/versions/1/restore');
  expect(call.body).toEqual({ base_version: 3 });
  await expect.poll(() => mockApi.callsTo('get_report_versions').length).toBe(2);
});

test('Restore: cancel sends nothing', async ({ page, mockApi }) => {
  const { panel } = await openHistory(page);
  await item(panel, 1).getByRole('button', { name: 'Restore' }).click();
  await page.getByRole('dialog', { name: 'Restore version' }).getByRole('button', { name: 'Cancel' }).click();
  expect(mockApi.callsTo('post_report_version_restore')).toEqual([]);
});

test('Restore conflict → message and reload', async ({ page, mockApi }) => {
  mockApi.use('post_report_version_restore', 'err_version_conflict');
  const { panel } = await openHistory(page);
  await item(panel, 1).getByRole('button', { name: 'Restore' }).click();
  await page.getByRole('dialog', { name: 'Restore version' }).getByRole('button', { name: 'Restore' }).click();
  await expect(page.getByRole('alert')).toContainText('This report changed elsewhere');
  await expect.poll(() => mockApi.callsTo('get_report').length).toBe(2);
});

test('the current version has no Restore button', async ({ page, mockApi }) => {
  const { panel } = await openHistory(page);
  await expect(item(panel, 3).getByRole('button', { name: 'Restore' })).toHaveCount(0);
});

test('History toggles closed', async ({ page, mockApi }) => {
  const { main } = await openHistory(page);
  await main.getByRole('button', { name: 'History' }).click();
  await expect(main.getByRole('region', { name: 'Version history' })).toHaveCount(0);
  expect(mockApi.callsTo('get_report_versions')).toHaveLength(1);
});
