// Answer API requests from contract/examples/ (used by UI tests and the dev server). No packages.
//
// A request is matched to an endpoint by method + path template from contract/endpoints.json.
// The answer is the chosen example case for that endpoint; by default the success case whose
// request query equals the request's query, else `ok`, else the first success case.
import { readFileSync, readdirSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

export const ROOT = fileURLToPath(new URL('../../../', import.meta.url));
export const CONTRACT = join(ROOT, 'contract');
export const STATIC = join(ROOT, 'static');

const readJson = (...p) => JSON.parse(readFileSync(join(...p), 'utf8'));
export const ENDPOINTS = readJson(CONTRACT, 'endpoints.json').endpoints;
const BY_ID = new Map(ENDPOINTS.map((e) => [e.id, e]));

export function loadExample(endpoint, name) {
  const p = join(CONTRACT, 'examples', endpoint, `${name}.json`);
  if (!existsSync(p)) throw new Error(`no contract example ${endpoint}/${name}`);
  return readJson(p);
}

export function cases(endpoint) {
  const dir = join(CONTRACT, 'examples', endpoint);
  if (!existsSync(dir)) return [];
  return readdirSync(dir).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5)).sort();
}

export const allCases = () => ENDPOINTS.flatMap((e) => cases(e.id).map((c) => [e.id, c]));

const sameQuery = (a = {}, b = {}) => {
  const ka = Object.keys(a).sort();
  const kb = Object.keys(b).sort();
  return ka.length === kb.length && ka.every((k, i) => k === kb[i] && String(a[k]) === String(b[k]));
};

export function defaultCase(endpoint, query = {}) {
  const names = cases(endpoint);
  const ok = names.filter((n) => loadExample(endpoint, n).status < 400);
  if (Object.keys(query).length) {
    const hit = ok.find((n) => sameQuery(loadExample(endpoint, n).request.query, query));
    if (hit) return hit;
  }
  return names.includes('ok') ? 'ok' : ok[0];
}

export function matchEndpoint(method, pathname) {
  const actual = pathname.replace(/\/+$/, '').split('/');
  for (const ep of ENDPOINTS) {
    if (ep.method !== method.toUpperCase()) continue;
    const pattern = ep.path.split('/');
    if (pattern.length !== actual.length) continue;
    const params = {};
    const ok = pattern.every((p, i) => {
      if (p.startsWith('{')) { params[p.slice(1, -1)] = decodeURIComponent(actual[i]); return true; }
      return p === actual[i];
    });
    if (ok) return { endpoint: ep.id, params };
  }
  return null;
}

const contentTypeFor = (endpoint, status, response) =>
  status < 400 && typeof response === 'string' && !BY_ID.get(endpoint).response_schema
    ? 'text/csv; charset=utf-8' : 'application/json';

export class MockRouter {
  constructor() {
    this.overrides = new Map(); // key `${endpoint} ${path ?? '*'}` → [case | {status, response}]
    this.calls = [];
    this.unmatched = [];
  }

  // use('put_report', 'err_version_conflict')
  // use('get_reports', ['ok_deleted', 'ok'])            sequence; the last one sticks
  // use('get_report', {status, response}, {path})     inline response, optionally for one path
  use(endpoint, choice, { path = null } = {}) {
    if (!BY_ID.has(endpoint)) throw new Error(`unknown endpoint ${endpoint}`);
    const seq = Array.isArray(choice) ? [...choice] : [choice];
    for (const c of seq) if (typeof c === 'string') loadExample(endpoint, c);
    this.overrides.set(`${endpoint} ${path ?? '*'}`, seq);
    return this;
  }

  #pick(endpoint, path, query) {
    for (const key of [`${endpoint} ${path}`, `${endpoint} *`]) {
      const seq = this.overrides.get(key);
      if (seq?.length) return seq.length > 1 ? seq.shift() : seq[0];
    }
    return defaultCase(endpoint, query);
  }

  // Returns {status, contentType, body} where body is a string.
  handle(method, pathname, query = {}, body = null) {
    const m = matchEndpoint(method, pathname);
    if (!m) {
      this.unmatched.push(`${method} ${pathname}`);
      return { status: 599, contentType: 'application/json',
        body: JSON.stringify({ error: `mock API: no contract endpoint for ${method} ${pathname}` }) };
    }
    const choice = this.#pick(m.endpoint, pathname, query);
    const ex = typeof choice === 'string' ? loadExample(m.endpoint, choice) : choice;
    this.calls.push({ endpoint: m.endpoint, case: typeof choice === 'string' ? choice : '(inline)',
      method, path: pathname, params: m.params, query, body });
    const text = typeof ex.response === 'string' ? ex.response : JSON.stringify(ex.response);
    return { status: ex.status, contentType: contentTypeFor(m.endpoint, ex.status, ex.response), body: text };
  }

  callsTo(endpoint) {
    return this.calls.filter((c) => c.endpoint === endpoint);
  }

  assertAllMatched() {
    if (this.unmatched.length) throw new Error(`requests with no contract endpoint: ${this.unmatched.join(', ')}`);
  }
}
