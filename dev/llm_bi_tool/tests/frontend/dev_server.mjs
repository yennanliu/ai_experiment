// Serve static/ plus a mock API built from contract/examples. No packages.
//
//   node tests/frontend/dev_server.mjs [--port 8001] [--case endpoint=case ...] [--quiet]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { join, normalize, extname, sep } from 'node:path';
import { MockRouter, STATIC } from './mock/contract_mock.mjs';

const TYPES = {
  '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8', '.json': 'application/json', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.ico': 'image/x-icon', '.md': 'text/plain; charset=utf-8',
};

function parseArgs(argv) {
  const out = { port: 8001, cases: [], quiet: false };
  for (let i = 0; i < argv.length; i++) {
    if (argv[i] === '--port') out.port = Number(argv[++i]);
    else if (argv[i] === '--case') out.cases.push(argv[++i]);
    else if (argv[i] === '--quiet') out.quiet = true;
  }
  return out;
}

const args = parseArgs(process.argv.slice(2));
const router = new MockRouter();
for (const c of args.cases) {
  const [ep, name] = c.split('=');
  router.use(ep, name);
}

async function readBody(req) {
  const chunks = [];
  for await (const c of req) chunks.push(c);
  const text = Buffer.concat(chunks).toString('utf8');
  if (!text) return null;
  try { return JSON.parse(text); } catch { return text; }
}

const server = createServer(async (req, res) => {
  const url = new URL(req.url, 'http://localhost');
  if (url.pathname.startsWith('/api/')) {
    const r = router.handle(req.method, url.pathname, Object.fromEntries(url.searchParams), await readBody(req));
    res.writeHead(r.status, { 'Content-Type': r.contentType });
    res.end(r.body);
    if (!args.quiet) console.log(`${req.method} ${url.pathname}${url.search} → ${r.status}`);
    return;
  }
  const rel = normalize(decodeURIComponent(url.pathname === '/' ? '/index.html' : url.pathname));
  const file = join(STATIC, rel);
  if (!file.startsWith(STATIC.endsWith(sep) ? STATIC : STATIC + sep)) { res.writeHead(403).end(); return; }
  try {
    const data = await readFile(file);
    res.writeHead(200, { 'Content-Type': TYPES[extname(file)] ?? 'application/octet-stream' });
    res.end(data);
  } catch {
    res.writeHead(404, { 'Content-Type': 'text/plain' }).end('not found');
  }
});

server.listen(args.port, '127.0.0.1', () => {
  console.log(`LLM BI dev server (static + mock API) on http://127.0.0.1:${args.port}`);
});
