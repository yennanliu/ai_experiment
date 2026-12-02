// API client for contract/endpoints.json. Pure: takes fetch as a parameter, no DOM.

export class ApiError extends Error {
  // Build from the contract error envelope {status, errors: [...]} plus the HTTP status,
  // or from a single {code, message} for client-side errors.
  constructor({ status = 0, errors = null, code = null, message = '' } = {}) {
    const list = errors ?? (code ? [{ stage: null, code, message, suggestions: [], path: null }] : []);
    const first = list[0] ?? { code: 'internal_error', message: '', stage: null };
    super(first.message ?? message);
    this.name = 'ApiError';
    this.status = status;
    this.errors = list;
    this.code = first.code;
    this.stage = first.stage ?? null;
    this.messages = list.map((e) => e.message).filter(Boolean);
    this.suggestions = [...new Set(list.flatMap((e) => e.suggestions ?? []))];
  }
}

export class ConflictError extends ApiError {
  constructor(fields) {
    super(fields);
    this.name = 'ConflictError';
  }
}

const enc = encodeURIComponent;
const reportPath = (id) => `/api/reports/${enc(id)}`;
const csvPath = (id, chartId) => `${reportPath(id)}/charts/${enc(chartId)}/csv`;

function toError(status, text) {
  let body = null;
  try { body = JSON.parse(text); } catch { /* not JSON */ }
  if (!body || !Array.isArray(body.errors) || body.errors.length === 0) {
    return new ApiError({ status, code: 'internal_error' });
  }
  const fields = { status, errors: body.errors };
  return status === 409 && body.errors[0].code === 'version_conflict' ? new ConflictError(fields) : new ApiError(fields);
}

export function createApi(fetchFn, base = '') {
  async function request(method, path, { body, query, raw = false } = {}) {
    let url = base + path;
    const qs = query ? new URLSearchParams(Object.entries(query).filter(([, v]) => v !== undefined && v !== null)).toString() : '';
    if (qs) url += `?${qs}`;
    const init = { method, headers: {} };
    if (body !== undefined) {
      init.body = JSON.stringify(body);
      init.headers['Content-Type'] = 'application/json';
    }
    let res;
    try {
      res = await fetchFn(url, init);
    } catch {
      throw new ApiError({ status: 0, code: 'network' });
    }
    const text = await res.text();
    if (!res.ok) throw toError(res.status, text);
    if (raw) return text;
    return text ? JSON.parse(text) : null;
  }

  return {
    health: () => request('GET', '/api/health'),
    query: (spec) => request('POST', '/api/query', { body: { spec } }),
    metrics: () => request('GET', '/api/metrics'),
    schema: () => request('GET', '/api/schema'),
    listReports: ({ deleted = false } = {}) => request('GET', '/api/reports', { query: deleted ? { deleted: 'true' } : null }),
    createReport: (body) => request('POST', '/api/reports', { body }),
    getReport: (id) => request('GET', reportPath(id)),
    saveReport: (id, body) => request('PUT', reportPath(id), { body }),
    deleteReport: (id) => request('DELETE', reportPath(id)),
    undeleteReport: (id) => request('POST', `${reportPath(id)}/undelete`),
    reportData: (id, { version } = {}) => request('GET', `${reportPath(id)}/data`, { query: { version } }),
    versions: (id) => request('GET', `${reportPath(id)}/versions`),
    getVersion: (id, v) => request('GET', `${reportPath(id)}/versions/${enc(v)}`),
    restoreVersion: (id, v, baseVersion) =>
      request('POST', `${reportPath(id)}/versions/${enc(v)}/restore`, { body: { base_version: baseVersion } }),
    diff: (id, from, to) => request('GET', `${reportPath(id)}/diff`, { query: { from: String(from), to: String(to) } }),
    chartCsv: (id, chartId) => request('GET', csvPath(id, chartId), { raw: true }),
    chartCsvUrl: (id, chartId) => base + csvPath(id, chartId),
    chat: (body) => request('POST', '/api/chat', { body }),
  };
}
