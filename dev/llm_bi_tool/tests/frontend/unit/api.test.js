import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createApi, ApiError, ConflictError } from '../../../static/js/lib/api.js';
import { endpoints, allExamples } from './contract.js';

// How each endpoint is called through the client, given the example request.
const seg = (r, i) => r.path.split('/')[i];
const id = (r) => Number(seg(r, 3));
const CALLS = {
  get_health: (api) => api.health(),
  post_query: (api, r) => api.query(r.body.spec),
  get_metrics: (api) => api.metrics(),
  get_schema: (api) => api.schema(),
  get_reports: (api, r) => api.listReports({ deleted: r.query?.deleted === 'true' }),
  post_reports: (api, r) => api.createReport(r.body),
  get_report: (api, r) => api.getReport(id(r)),
  put_report: (api, r) => api.saveReport(id(r), r.body),
  delete_report: (api, r) => api.deleteReport(id(r)),
  post_report_undelete: (api, r) => api.undeleteReport(id(r)),
  get_report_data: (api, r) => api.reportData(id(r), r.query?.version ? { version: Number(r.query.version) } : {}),
  get_report_versions: (api, r) => api.versions(id(r)),
  get_report_version: (api, r) => api.getVersion(id(r), Number(seg(r, 5))),
  post_report_version_restore: (api, r) => api.restoreVersion(id(r), Number(seg(r, 5)), r.body.base_version),
  get_report_diff: (api, r) => api.diff(id(r), Number(r.query.from), Number(r.query.to)),
  get_chart_csv: (api, r) => api.chartCsv(id(r), seg(r, 5)),
  post_chat: (api, r) => api.chat(r.body),
};

function fakeFetch(status, response, contentType) {
  const calls = [];
  const fn = async (url, init = {}) => {
    calls.push({ url, init });
    const text = typeof response === 'string' ? response : JSON.stringify(response);
    return new Response(text, { status, headers: { 'Content-Type': contentType ?? (typeof response === 'string' ? 'text/csv' : 'application/json') } });
  };
  fn.calls = calls;
  return fn;
}

test('every contract endpoint has a client call', () => {
  assert.deepEqual(Object.keys(CALLS).sort(), endpoints().map((e) => e.id).sort());
});

for (const { ep, name, ex } of allExamples()) {
  test(`${ep}/${name}: request shape and response handling`, async () => {
    const fetchFn = fakeFetch(ex.status, ex.response);
    const run = CALLS[ep](createApi(fetchFn), ex.request);

    if (ex.status < 400) {
      assert.deepEqual(await run, ex.response);
    } else {
      const err = await run.then(() => null, (e) => e);
      const first = ex.response.errors[0];
      assert.ok(err instanceof ApiError, 'rejects with ApiError');
      assert.equal(err.code, first.code);
      assert.equal(err.message, first.message);
      assert.equal(err.stage, first.stage);
      assert.equal(err.status, ex.status);
      assert.deepEqual(err.errors, ex.response.errors);
      assert.deepEqual(err.suggestions, [...new Set(ex.response.errors.flatMap((e) => e.suggestions))]);
      assert.equal(err instanceof ConflictError, ex.status === 409 && first.code === 'version_conflict');
    }

    assert.equal(fetchFn.calls.length, 1);
    const { url, init } = fetchFn.calls[0];
    const u = new URL(url, 'http://x');
    assert.equal(u.pathname, ex.request.path);
    assert.deepEqual(Object.fromEntries(u.searchParams), ex.request.query ?? {});
    assert.equal((init.method ?? 'GET').toUpperCase(), ex.request.method);
    if (ex.request.body === undefined) {
      assert.equal(init.body, undefined);
    } else {
      assert.deepEqual(JSON.parse(init.body), ex.request.body);
      assert.equal(init.headers['Content-Type'], 'application/json');
    }
  });
}

test('several errors: first one is the code/message, suggestions merged', async () => {
  const api = createApi(fakeFetch(400, { status: 'rejected', errors: [
    { stage: 'validate', code: 'unknown_metric', message: 'A', suggestions: ['revenue'], path: null },
    { stage: 'validate', code: 'unknown_dimension', message: 'B', suggestions: ['region', 'revenue'], path: null }] }));
  const err = await api.metrics().catch((e) => e);
  assert.equal(err.code, 'unknown_metric');
  assert.deepEqual(err.messages, ['A', 'B']);
  assert.deepEqual(err.suggestions, ['revenue', 'region']);
});

test('network failure becomes ApiError("network")', async () => {
  const api = createApi(async () => { throw new TypeError('Failed to fetch'); });
  const err = await api.listReports().catch((e) => e);
  assert.ok(err instanceof ApiError);
  assert.equal(err.code, 'network');
  assert.equal(err.status, 0);
});

test('non-JSON error body still becomes a typed ApiError', async () => {
  const api = createApi(fakeFetch(502, '<html>Bad gateway</html>', 'text/html'));
  const err = await api.metrics().catch((e) => e);
  assert.ok(err instanceof ApiError);
  assert.equal(err.code, 'internal_error');
  assert.equal(err.status, 502);
});

test('listReports without options sends no query', async () => {
  const f = fakeFetch(200, { reports: [] });
  await createApi(f).listReports();
  assert.equal(f.calls[0].url, '/api/reports');
});

test('reportData can ask for a version', async () => {
  const f = fakeFetch(200, { report_id: 1, version: 1, charts: [] });
  await createApi(f).reportData(1, { version: 1 });
  assert.equal(f.calls[0].url, '/api/reports/1/data?version=1');
});

test('chartCsvUrl builds the download URL; path segments are encoded', async () => {
  const api = createApi(fakeFetch(200, 'a\n'));
  assert.equal(api.chartCsvUrl(1, 'c_7f3a'), '/api/reports/1/charts/c_7f3a/csv');
  assert.equal(api.chartCsvUrl(1, 'c x'), '/api/reports/1/charts/c%20x/csv');
});
