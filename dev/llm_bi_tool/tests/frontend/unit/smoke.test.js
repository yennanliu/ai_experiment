import { test } from 'node:test';
import assert from 'node:assert/strict';
import { VERSION } from '../../../static/js/lib/version.js';

test('version module exports a version string', () => {
  assert.equal(typeof VERSION, 'string');
  assert.match(VERSION, /^\d+\.\d+\.\d+$/);
});
