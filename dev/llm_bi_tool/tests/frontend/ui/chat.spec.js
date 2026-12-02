// F6: natural-language CRUD with preview before save (FR-1, FR-1.8).
// Nothing is saved until the user clicks Save or confirms.
import { test, expect } from './fixtures.js';
import { loadExample } from '../mock/contract_mock.mjs';

const ex = (name) => loadExample('post_chat', name);
const REPORT = loadExample('get_report', 'ok').response;

const chatPanel = (page) => page.getByRole('complementary', { name: 'Chat' });
const log = (page) => chatPanel(page).getByRole('log', { name: 'Conversation' });

async function openReport(page) {
  await page.goto('/#/reports/1');
  const main = page.getByRole('main');
  await expect(main.locator('.chart-card')).toHaveCount(2);
  return main;
}

async function send(page, text) {
  const chat = chatPanel(page);
  await chat.getByLabel('Message').fill(text);
  await chat.getByRole('button', { name: 'Send' }).click();
  return chat;
}

const lastChat = (mockApi) => mockApi.callsTo('post_chat').at(-1).body;
const nothingSaved = (mockApi) => {
  expect(mockApi.callsTo('put_report')).toEqual([]);
  expect(mockApi.callsTo('post_reports')).toEqual([]);
  expect(mockApi.callsTo('delete_report')).toEqual([]);
};

test('send → POST /api/chat with the text and the open report as context', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'ask_metric');
  await openReport(page);
  const chat = await send(page, 'how many orders last week?');
  await expect(log(page).locator('.chat-msg[data-role="user"]')).toHaveText(['how many orders last week?']);
  await expect(log(page)).toContainText(ex('ask_metric').response.message);
  expect(lastChat(mockApi)).toEqual({ text: 'how many orders last week?',
    context: { report_id: 1, version: REPORT.current_version, chart_id: null } });
  await expect(chat.getByLabel('Message')).toHaveValue('');
});

test('no report open → text only', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'ask_metric');
  await page.goto('/');
  await send(page, 'how many orders last week?');
  await expect(log(page)).toContainText(ex('ask_metric').response.message);
  expect(lastChat(mockApi)).toEqual({ text: 'how many orders last week?' });
});

test('empty message is not sent', async ({ page, mockApi }) => {
  await page.goto('/');
  await send(page, '   ');
  expect(mockApi.callsTo('post_chat')).toEqual([]);
});

test('input is disabled while waiting', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'ask_metric');
  await page.addInitScript(() => {
    const realFetch = window.fetch;
    window.__release = null;
    window.fetch = (url, init) => (String(url).includes('/api/chat')
      ? new Promise((res) => { window.__release = () => res(realFetch(url, init)); })
      : realFetch(url, init));
  });
  await page.goto('/');
  const chat = await send(page, 'how many orders last week?');
  await expect(chat.getByLabel('Message')).toBeDisabled();
  await expect(chat.getByRole('button', { name: 'Send' })).toBeDisabled();
  await expect(chat.getByRole('status')).toContainText('Thinking');
  await page.waitForFunction(() => window.__release !== null);
  await page.evaluate(() => window.__release());
  await expect(chat.getByLabel('Message')).toBeEnabled();
  await expect(chat.getByRole('status').filter({ hasText: 'Thinking' })).toHaveCount(0);
});

test('ask_metric → answer with a table and details', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'ask_metric');
  await page.goto('/');
  await send(page, 'how many orders last week?');
  const answer = log(page).locator('.chat-msg[data-kind="answer"]');
  await expect(answer.getByRole('table')).toContainText('412');
  await answer.getByRole('button', { name: 'Details' }).click();
  await expect(answer.getByRole('region', { name: 'Details' })).toContainText('paid orders only');
});

test('create_chart preview → chart, interpretation, SQL, Save / Discard', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'create_chart_preview');
  await openReport(page);
  await send(page, 'monthly revenue by region for the last 3 months as a bar chart, add it here');
  const preview = log(page).getByRole('region', { name: 'Preview' });
  const p = ex('create_chart_preview').response.preview;
  await expect(preview).toContainText(ex('create_chart_preview').response.message);
  for (const c of p.changes) await expect(preview).toContainText(c);
  await expect(preview.locator('.chart-card')).toHaveCount(p.changed_chart_ids.length);
  await expect(preview.locator('.chart-card__title')).toHaveText(['Monthly revenue by region']);
  await expect(preview.locator('canvas')).toHaveCount(1);
  await preview.getByRole('button', { name: 'Details' }).click();
  await expect(preview.locator('pre.sql')).toContainText('SELECT');
  await expect(preview.getByRole('button', { name: 'Save' })).toBeVisible();
  await expect(preview.getByRole('button', { name: 'Discard' })).toBeVisible();
  nothingSaved(mockApi);
});

test('Save → PUT a new version with the preview base_version, source nl and the prompt', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'create_chart_preview');
  const saved = { ...REPORT, version: 4, current_version: 4, doc: ex('create_chart_preview').response.preview.doc };
  mockApi.use('put_report', { status: 200, response: saved });
  const main = await openReport(page);
  const text = 'monthly revenue by region for the last 3 months as a bar chart, add it here';
  await send(page, text);
  const preview = log(page).getByRole('region', { name: 'Preview' });
  await preview.getByRole('button', { name: 'Save' }).click();
  await expect(preview).toContainText('Saved as version 4');
  await expect(preview.getByRole('button', { name: 'Save' })).toHaveCount(0);
  const p = ex('create_chart_preview').response.preview;
  const put = mockApi.callsTo('put_report')[0];
  expect(put.path).toBe('/api/reports/1');
  expect(put.body).toEqual({ base_version: p.base_version, doc: p.doc, source: 'nl', prompt: text });
  await expect(main.locator('.report__meta')).toContainText('Version 4');
  await expect(main.locator('.chart-card')).toHaveCount(3);
});

test('Discard → nothing saved', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'create_chart_preview');
  await openReport(page);
  await send(page, 'monthly revenue by region for the last 3 months as a bar chart, add it here');
  const preview = log(page).getByRole('region', { name: 'Preview' });
  await preview.getByRole('button', { name: 'Discard' }).click();
  await expect(preview).toContainText('Discarded');
  await expect(preview.getByRole('button', { name: 'Save' })).toHaveCount(0);
  nothingSaved(mockApi);
});

test('Save conflict → message, nothing overwritten, report reloaded', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'create_chart_preview');
  mockApi.use('put_report', 'err_version_conflict');
  await openReport(page);
  await send(page, 'monthly revenue by region for the last 3 months as a bar chart, add it here');
  const preview = log(page).getByRole('region', { name: 'Preview' });
  await preview.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByRole('alert')).toContainText('This report changed elsewhere');
  await expect(preview).toContainText('Not saved');
  await expect.poll(() => mockApi.callsTo('get_report').length).toBe(2);
});

test('create_report preview → Save → POST /api/reports, then the new report opens', async ({ page, mockApi }) => {
  const res = ex('create_report_preview').response;
  const created = { ...REPORT, id: 5, name: 'Weekly Ops', version: 1, current_version: 1, doc: res.preview.doc };
  mockApi.use('post_chat', 'create_report_preview');
  mockApi.use('post_reports', { status: 201, response: created });
  mockApi.use('get_report_data', { status: 200, response: { report_id: 5, version: 1,
    charts: res.preview.results } });
  await page.goto('/');
  const text = 'make a Weekly Ops report with orders last week';
  await send(page, text);
  const preview = log(page).getByRole('region', { name: 'Preview' });
  await expect(preview).toContainText("Create report 'Weekly Ops'");
  await expect(preview.locator('.kpi')).toContainText('412');
  await preview.getByRole('button', { name: 'Save' }).click();
  expect(mockApi.callsTo('post_reports')[0].body).toEqual({ name: 'Weekly Ops', charts: res.preview.doc.charts,
    source: 'nl', prompt: text });
  await expect.poll(() => page.evaluate(() => location.hash)).toBe('#/reports/5');
  await expect(page.getByRole('main').getByRole('heading', { level: 1 })).toHaveText('Weekly Ops');
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Weekly Ops' })).toBeVisible();
});

test('update preview: chart context from the chart menu, and what changed is shown', async ({ page, mockApi }) => {
  mockApi.use('post_chat', ['ask_metric', 'update_chart_preview']);
  const main = await openReport(page);
  const card = main.locator('.chart-card[data-chart-id="c_7f3a"]');
  await card.getByRole('button', { name: 'Chart menu' }).click();
  await card.getByRole('menuitem', { name: 'Ask in chat' }).click();
  const chat = chatPanel(page);
  await expect(chat.getByLabel('Message')).toBeFocused();
  await expect(chat.locator('.chat__context')).toContainText('Revenue by region');
  await send(page, 'make it a line chart');
  await expect(log(page).locator('.chat-msg[data-role="assistant"]')).toHaveCount(1);
  await send(page, 'only show North');
  const body = lastChat(mockApi);
  expect(body.context).toEqual({ report_id: 1, version: 3, chart_id: 'c_7f3a' });
  const preview = log(page).getByRole('region', { name: 'Preview' });
  await expect(preview).toContainText('Filter added: region = North');
  await expect(preview.locator('.chart-card')).toHaveCount(1);
  nothingSaved(mockApi);
});

test('chart context can be cleared', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'ask_metric');
  const main = await openReport(page);
  const card = main.locator('.chart-card[data-chart-id="c_7f3a"]');
  await card.getByRole('button', { name: 'Chart menu' }).click();
  await card.getByRole('menuitem', { name: 'Ask in chat' }).click();
  await chatPanel(page).getByRole('button', { name: 'Clear chart context' }).click();
  await expect(chatPanel(page).locator('.chat__context')).toHaveCount(0);
  await send(page, 'how many orders last week?');
  expect(lastChat(mockApi).context.chart_id).toBe(null);
});

test('"No, I meant…" follow-up sends the earlier turns as history and keeps the context', async ({ page, mockApi }) => {
  mockApi.use('post_chat', ['ask_metric', 'ask_metric']);
  await openReport(page);
  await send(page, 'how many orders last week?');
  await expect(log(page).locator('.chat-msg[data-role="assistant"]')).toHaveCount(1);
  await send(page, 'no, I meant revenue');
  const body = lastChat(mockApi);
  expect(body.text).toBe('no, I meant revenue');
  expect(body.context).toEqual({ report_id: 1, version: 3, chart_id: null });
  expect(body.history).toEqual([
    { role: 'user', text: 'how many orders last week?' },
    { role: 'assistant', text: ex('ask_metric').response.message },
  ]);
});

test('clarify → options; clicking one sends it as the next message', async ({ page, mockApi }) => {
  mockApi.use('post_chat', ['clarify', 'ask_metric']);
  await page.goto('/');
  await send(page, 'show sales');
  const c = ex('clarify').response.clarification;
  const msg = log(page).locator('.chat-msg[data-kind="clarify"]');
  await expect(msg).toContainText(c.question);
  for (const o of c.options) await expect(msg.getByRole('button', { name: o })).toBeVisible();
  await msg.getByRole('button', { name: 'Revenue' }).click();
  await expect.poll(() => mockApi.callsTo('post_chat').length).toBe(2);
  expect(lastChat(mockApi).text).toBe('Revenue');
  expect(lastChat(mockApi).history.at(-1)).toEqual({ role: 'assistant', text: ex('clarify').response.message });
  await expect(msg.getByRole('button', { name: 'Revenue' })).toHaveCount(0);
});

test('unsupported → suggested metrics as chips that fill the input', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'unsupported');
  await page.goto('/');
  await send(page, 'NPS by region');
  const msg = log(page).locator('.chat-msg[data-kind="suggestions"]');
  await expect(msg).toContainText(ex('unsupported').response.message);
  for (const s of ex('unsupported').response.suggestions) await expect(msg.getByRole('button', { name: s })).toBeVisible();
  await msg.getByRole('button', { name: 'revenue' }).click();
  await expect(chatPanel(page).getByLabel('Message')).toHaveValue('Show me revenue');
  expect(mockApi.callsTo('post_chat')).toHaveLength(1);
});

test('delete_report → confirm dialog → DELETE', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'delete_needs_confirm');
  await openReport(page);
  await send(page, 'delete this report');
  const dialog = page.getByRole('dialog', { name: 'Delete report' });
  await expect(dialog).toContainText("Delete the report 'Sales Overview'?");
  await dialog.getByRole('button', { name: 'Delete' }).click();
  await expect.poll(() => mockApi.callsTo('delete_report').length).toBe(1);
  expect(mockApi.callsTo('delete_report')[0].path).toBe('/api/reports/1');
  await expect.poll(() => page.evaluate(() => location.hash)).toBe('#/');
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Sales Overview' })).toHaveCount(0);
  await expect(log(page).locator('.chat-msg[data-kind="confirm"]')).toContainText('Deleted');
});

test('delete_report → cancel → nothing deleted', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'delete_needs_confirm');
  await openReport(page);
  await send(page, 'delete this report');
  await page.getByRole('dialog', { name: 'Delete report' }).getByRole('button', { name: 'Cancel' }).click();
  await expect(log(page).locator('.chat-msg[data-kind="confirm"]')).toContainText('Cancelled');
  nothingSaved(mockApi);
});

test('delete_chart → confirm → PUT a version without the chart', async ({ page, mockApi }) => {
  mockApi.use('post_chat', { status: 200, response: { intent: 'delete_chart',
    message: "Remove 'Average order value' from 'Sales Overview'?",
    confirm: { action: 'delete_chart', report_id: 1, chart_id: 'c_91b0', name: 'Average order value' } } });
  await openReport(page);
  await send(page, 'remove the AOV chart');
  const dialog = page.getByRole('dialog', { name: 'Remove chart' });
  await expect(dialog).toContainText("Remove 'Average order value' from 'Sales Overview'?");
  await dialog.getByRole('button', { name: 'Remove' }).click();
  await expect.poll(() => mockApi.callsTo('put_report').length).toBe(1);
  const body = mockApi.callsTo('put_report')[0].body;
  expect(body.base_version).toBe(3);
  expect(body.source).toBe('nl');
  expect(body.prompt).toBe('remove the AOV chart');
  expect(body.doc.charts.map((c) => c.id)).toEqual(['c_7f3a']);
});

test('open → the report opens', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'open');
  await page.goto('/');
  await send(page, 'open sales overview');
  await expect.poll(() => page.evaluate(() => location.hash)).toBe('#/reports/1');
  await expect(page.getByRole('main').locator('.chart-card')).toHaveCount(2);
});

test('list → links to each report', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'list');
  await page.goto('/');
  await send(page, 'show me my reports');
  const msg = log(page).locator('.chat-msg[data-kind="reports"]');
  for (const r of ex('list').response.reports) await expect(msg.getByRole('link', { name: r.name })).toBeVisible();
  await msg.getByRole('link', { name: 'Sales Overview' }).click();
  await expect.poll(() => page.evaluate(() => location.hash)).toBe('#/reports/1');
});

test('LLM unavailable → message in the chat; the rest of the app still works', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'err_llm_unavailable');
  await page.goto('/');
  await send(page, 'monthly revenue');
  const msg = log(page).locator('.chat-msg[data-kind="error"]');
  await expect(msg).toContainText(ex('err_llm_unavailable').response.errors[0].message);
  await expect(chatPanel(page).getByLabel('Message')).toBeEnabled();
  await page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name: 'Sales Overview' }).click();
  await expect(page.getByRole('main').locator('.chart-card')).toHaveCount(2);
});

test('unknown metric after repair → error with suggestion chips', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'err_unknown_metric_after_repair');
  await page.goto('/');
  await send(page, 'profit margin by month');
  const msg = log(page).locator('.chat-msg[data-kind="error"]');
  await expect(msg).toContainText("There is no metric called 'profit_margin'.");
  await msg.getByRole('button', { name: 'aov' }).click();
  await expect(chatPanel(page).getByLabel('Message')).toHaveValue('Show me aov');
});

test('Enter sends, Shift+Enter adds a line', async ({ page, mockApi }) => {
  mockApi.use('post_chat', 'ask_metric');
  await page.goto('/');
  const input = chatPanel(page).getByLabel('Message');
  await input.fill('how many');
  await input.press('Shift+Enter');
  await input.type('orders?');
  expect(mockApi.callsTo('post_chat')).toEqual([]);
  await input.press('Enter');
  await expect.poll(() => mockApi.callsTo('post_chat').length).toBe(1);
  expect(lastChat(mockApi).text).toBe('how many\norders?');
});

test('no console errors through a chat flow', async ({ page, mockApi, consoleErrors }) => {
  mockApi.use('post_chat', ['create_chart_preview']);
  await openReport(page);
  await send(page, 'add it');
  await log(page).getByRole('region', { name: 'Preview' }).getByRole('button', { name: 'Discard' }).click();
  expect(consoleErrors).toEqual([]);
});
