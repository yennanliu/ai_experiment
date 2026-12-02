// E2E chat against the real orchestrator, with a scripted fake LLM.
import { test, expect } from '../ui/fixtures.js';
import { CHARTS, action, createReport, openReport, qs, scriptLlm, sendChat, uniqueName } from './helpers.js';

test.afterEach(async ({ consoleErrors }) => {
  expect(consoleErrors, 'no console errors').toEqual([]);
});

test('LLM down → message in the chat; the app still works', async ({ page, request }) => {
  await scriptLlm(request, []);
  const r = await createReport(request, uniqueName('LLM down'), [CHARTS.kpi]);
  await openReport(page, r, 1);
  await sendChat(page, 'monthly revenue');
  await expect(page.locator('.chat-msg--error')).toBeVisible();
  await page.getByRole('main').getByRole('button', { name: 'Refresh' }).click();
  await expect(page.getByRole('main').locator('.chart-card .kpi')).toHaveCount(1);
});

test('create_chart → preview → Save adds the chart as a new version', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Chat add'), [CHARTS.kpi]);
  await scriptLlm(request, [action('create_chart', 'Here is revenue by month and region.', {
    title: 'Monthly revenue by region', query_spec: qs(['revenue'], { dimensions: ['region'], grain: 'month', range: 'last_3_months' }),
    viz_spec: { type: 'bar', x: 'month', y: ['revenue'], series: 'region' } })]);
  const main = await openReport(page, r, 1);
  await sendChat(page, 'monthly revenue by region as a bar chart');
  const preview = page.getByRole('region', { name: 'Preview' });
  await expect(preview.locator('.chart-card canvas')).toHaveCount(1);
  await preview.getByRole('button', { name: 'Save' }).click();
  await expect(preview).toContainText('Saved as version 2');
  await expect(main.locator('.report__meta')).toContainText('Version 2');
  await expect(main.locator('.chart-card')).toHaveCount(2);
  const { versions } = await (await request.get(`/api/reports/${r.id}/versions`)).json();
  expect(versions[0]).toMatchObject({ version: 2, source: 'nl', prompt: 'monthly revenue by region as a bar chart' });
});

test('Discard saves nothing', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Chat discard'), [CHARTS.kpi]);
  await scriptLlm(request, [action('create_chart', 'Preview.', {
    title: 'Orders by status', query_spec: qs(['order_count'], { dimensions: ['status'] }),
    viz_spec: { type: 'bar', x: 'status', y: ['order_count'] } })]);
  await openReport(page, r, 1);
  await sendChat(page, 'orders by status');
  await page.getByRole('region', { name: 'Preview' }).getByRole('button', { name: 'Discard' }).click();
  const { current_version } = await (await request.get(`/api/reports/${r.id}`)).json();
  expect(current_version).toBe(1);
});

test('create_report → Save → the new report opens', async ({ page, request }) => {
  const name = uniqueName('Weekly Ops');
  await scriptLlm(request, [action('create_report', 'A new report.', {
    report_name: name, title: 'Orders', query_spec: qs(['order_count']), viz_spec: { type: 'kpi' } })]);
  await page.goto('/');
  await sendChat(page, 'make a weekly ops report');
  const preview = page.getByRole('region', { name: 'Preview' });
  await expect(preview.locator('.kpi')).toBeVisible();
  await preview.getByRole('button', { name: 'Save' }).click();
  await expect(page.getByRole('main').getByRole('heading', { level: 1 })).toHaveText(name);
  await expect(page.getByRole('main').locator('.chart-card .kpi')).toHaveCount(1);
  await expect(page.getByRole('navigation', { name: 'Reports' }).getByRole('link', { name })).toBeVisible();
});

test('update_chart with chart context → preview of the change → Save', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Chat update'), [CHARTS.line]);
  await scriptLlm(request, [action('update_chart', 'Filtered to North.', {
    query_spec: qs(['revenue'], { dimensions: ['region'], grain: 'month', range: 'last_3_months',
      filters: [{ field: 'region', op: '=', values: ['North'] }] }) })]);
  const main = await openReport(page, r, 1);
  const card = main.locator('.chart-card[data-chart-id="c_line01"]');
  await card.getByRole('button', { name: 'Chart menu' }).click();
  await card.getByRole('menuitem', { name: 'Ask in chat' }).click();
  await sendChat(page, 'only show North');
  const preview = page.getByRole('region', { name: 'Preview' });
  await expect(preview.locator('.preview__changes')).toContainText(/filter/i); // server wording varies
  await preview.getByRole('button', { name: 'Save' }).click();
  await expect(main.locator('.report__meta')).toContainText('Version 2');
  const saved = await (await request.get(`/api/reports/${r.id}`)).json();
  expect(saved.doc.charts[0].query_spec.filters).toEqual([{ field: 'region', op: '=', values: ['North'] }]);
});

test('clarify → pick an option → answer', async ({ page, request }) => {
  await scriptLlm(request, [
    action('clarify', 'Which measure of sales do you mean?', { options: ['Revenue', 'Order count'] }),
    action('ask_metric', 'Order count.', { query_spec: qs(['order_count']) }),
  ]);
  await page.goto('/');
  await sendChat(page, 'show sales');
  const msg = page.locator('.chat-msg[data-kind="clarify"]');
  await msg.getByRole('button', { name: 'Order count' }).click();
  await expect(page.locator('.chat-msg[data-kind="answer"] table')).toBeVisible();
});

test('unsupported → suggestion chips', async ({ page, request }) => {
  await scriptLlm(request, [action('unsupported', 'No NPS metric yet.', { suggestions: ['order_count', 'revenue'] })]);
  await page.goto('/');
  await sendChat(page, 'NPS by region');
  await page.locator('.chat-msg[data-kind="suggestions"]').getByRole('button', { name: 'revenue' }).click();
  await expect(page.getByRole('complementary', { name: 'Chat' }).getByLabel('Message')).toHaveValue('Show me revenue');
});

test('delete_report → confirm → deleted', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Chat delete'), [CHARTS.kpi]);
  await scriptLlm(request, [action('delete_report', 'Delete it?')]);
  await openReport(page, r, 1);
  await sendChat(page, 'delete this report');
  await page.getByRole('dialog', { name: 'Delete report' }).getByRole('button', { name: 'Delete' }).click();
  await expect(page.locator('.chat-msg[data-kind="confirm"]')).toContainText('Deleted');
  const { reports } = await (await request.get('/api/reports')).json();
  expect(reports.map((x) => x.id)).not.toContain(r.id);
});

test('open / list → navigate to the report', async ({ page, request }) => {
  const r = await createReport(request, uniqueName('Openable'), [CHARTS.kpi]);
  await scriptLlm(request, [action('open', 'Opening.', { report_name: r.name }), action('list', 'Your reports.')]);
  await page.goto('/');
  await sendChat(page, `open ${r.name}`);
  await expect(page.getByRole('main').getByRole('heading', { level: 1 })).toHaveText(r.name);
  await sendChat(page, 'show me my reports');
  await expect(page.locator('.chat-msg[data-kind="reports"]').getByRole('link', { name: r.name })).toBeVisible();
});
