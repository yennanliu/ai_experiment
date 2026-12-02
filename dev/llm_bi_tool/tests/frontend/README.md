# Frontend tests

Node ≥ 20, for tests only (`doc/plan_frontend.md`). Nothing in this folder is served to the browser.

| Suite | Command (from `dev/llm_bi_tool/`) |
|---|---|
| Unit (logic modules, no packages) | `node --test 'tests/frontend/unit/**/*.test.js'` |
| UI (Chromium, API mocked from `contract/examples/`) | `cd tests/frontend && npm ci && npx playwright install chromium && npx playwright test` |
| Dev server (static + mock API on :8001) | `node tests/frontend/dev_server.mjs [--case get_reports=ok_deleted]` |

`mockApi` fixture (`ui/fixtures.js`): every `/api/` request is answered from a contract example (`mock/contract_mock.mjs`). Per test: `mockApi.use('put_report', 'err_version_conflict')`, a sequence `use(ep, ['a', 'b'])`, an inline response `use(ep, {status, response})`, or one path only `use(ep, choice, {path: '/api/reports/2'})`. A request with no contract endpoint fails the test. `mockApi.callsTo(ep)` lists what the page sent.
