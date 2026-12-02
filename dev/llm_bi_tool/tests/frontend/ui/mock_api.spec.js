// The mock router answers every contract example exactly, and fails loudly otherwise.
import { test, expect } from './fixtures.js';
import { allCases, loadExample } from '../mock/contract_mock.mjs';

// A same-origin page that does not start the app, so only the test's own requests hit the mock.
const BLANK = '/js/package.json';

async function send(page, { method, url, body = null }) {
  return page.evaluate(async ({ method, url, body }) => {
    const init = { method, headers: {} };
    if (body !== null && body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers['Content-Type'] = 'application/json';
    }
    const r = await fetch(url, init);
    return { status: r.status, contentType: r.headers.get('content-type') || '', text: await r.text() };
  }, { method, url, body });
}

const urlOf = (req) => {
  const q = new URLSearchParams(req.query ?? {}).toString();
  return req.path + (q ? `?${q}` : '');
};

for (const [endpoint, name] of allCases()) {
  test(`answers ${endpoint}/${name}`, async ({ page, mockApi }) => {
    const ex = loadExample(endpoint, name);
    mockApi.use(endpoint, name);
    await page.goto(BLANK);
    const got = await send(page, { method: ex.request.method, url: urlOf(ex.request), body: ex.request.body });
    expect(got.status).toBe(ex.status);
    if (typeof ex.response === 'string') {
      expect(got.contentType).toContain('text/csv');
      expect(got.text).toBe(ex.response);
    } else {
      expect(got.contentType).toContain('application/json');
      expect(JSON.parse(got.text)).toEqual(ex.response);
    }
    const last = mockApi.calls.at(-1);
    expect(last.endpoint).toBe(endpoint);
    expect(last.body).toEqual(ex.request.body ?? null);
  });
}

test('an unknown request fails loudly', async ({ page, mockApi }) => {
  await page.goto(BLANK);
  const got = await send(page, { method: 'GET', url: '/api/nope' });
  expect(got.status).toBe(599);
  expect(() => mockApi.assertAllMatched()).toThrow('/api/nope');
  mockApi.unmatched.length = 0; // so this test's own teardown passes
});

test('an unknown case name fails loudly', async ({ mockApi }) => {
  expect(() => mockApi.use('get_reports', 'no_such_case')).toThrow('no_such_case');
  expect(() => mockApi.use('no_such_endpoint', 'ok')).toThrow('no_such_endpoint');
});

test('a sequence of cases is served in order; the last one sticks', async ({ page, mockApi }) => {
  mockApi.use('get_reports', ['ok_deleted', 'ok']);
  await page.goto(BLANK);
  const bodies = [];
  for (let i = 0; i < 3; i++) bodies.push(JSON.parse((await send(page, { method: 'GET', url: '/api/reports' })).text));
  expect(bodies[0].reports[0].name).toBe('Churn (old)');
  expect(bodies[1].reports[0].name).toBe('Sales Overview');
  expect(bodies[2]).toEqual(bodies[1]);
});

test('the default case matches the query string', async ({ page, mockApi }) => {
  await page.goto(BLANK);
  await send(page, { method: 'GET', url: '/api/reports?deleted=true' });
  expect(mockApi.calls.at(-1).case).toBe('ok_deleted');
  await send(page, { method: 'GET', url: '/api/reports' });
  expect(mockApi.calls.at(-1).case).toBe('ok');
});

test('inline responses and path-specific overrides', async ({ page, mockApi }) => {
  mockApi.use('get_report', { status: 200, response: { custom: true } }, { path: '/api/reports/7' });
  await page.goto(BLANK);
  const custom = await send(page, { method: 'GET', url: '/api/reports/7' });
  const normal = await send(page, { method: 'GET', url: '/api/reports/1' });
  expect(JSON.parse(custom.text)).toEqual({ custom: true });
  expect(JSON.parse(normal.text).name).toBe('Sales Overview');
  expect(mockApi.callsTo('get_report').map((c) => c.params.report_id)).toEqual(['7', '1']);
});
