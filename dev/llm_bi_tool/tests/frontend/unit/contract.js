// Test helper: read contract files from Node unit tests.
import { readFileSync, readdirSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { join } from 'node:path';

export const CONTRACT = fileURLToPath(new URL('../../../contract/', import.meta.url));
export const readJson = (...p) => JSON.parse(readFileSync(join(CONTRACT, ...p), 'utf8'));
export const endpoints = () => readJson('endpoints.json').endpoints;
export const errorCodes = () => readJson('error_codes.json').codes;
export const schema = (name) => readJson('schemas', `${name}.json`);
export const exampleNames = (ep) =>
  readdirSync(join(CONTRACT, 'examples', ep)).filter((f) => f.endsWith('.json')).map((f) => f.slice(0, -5)).sort();
export const example = (ep, name) => readJson('examples', ep, `${name}.json`);
export const allExamples = () =>
  endpoints().flatMap((e) => exampleNames(e.id).map((name) => ({ ep: e.id, name, ex: example(e.id, name) })));
