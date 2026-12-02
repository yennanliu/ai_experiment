import { test } from 'node:test';
import assert from 'node:assert/strict';
import { USER_MESSAGES, describeError, warningText } from '../../../static/js/lib/errors.js';
import { ApiError } from '../../../static/js/lib/api.js';
import { errorCodes } from './contract.js';

test('every contract error and warning code has a user message (meta-test)', () => {
  const missing = errorCodes().map((c) => c.code).filter((c) => !USER_MESSAGES[c]);
  assert.deepEqual(missing, []);
});

test('client-side codes have messages', () => {
  assert.ok(USER_MESSAGES.network);
  assert.ok(USER_MESSAGES.internal_error);
});

test('describeError: title from the code, every server message, merged suggestions', () => {
  const e = new ApiError({ status: 400, errors: [
    { stage: 'validate', code: 'unknown_metric', message: "No metric 'revnue'.", suggestions: ['revenue'] },
    { stage: 'validate', code: 'unknown_dimension', message: "No dimension 'country'.", suggestions: ['region'] }] });
  assert.deepEqual(describeError(e), {
    title: USER_MESSAGES.unknown_metric,
    messages: ["No metric 'revnue'.", "No dimension 'country'."],
    suggestions: ['revenue', 'region'],
  });
});

test('describeError for network and unknown codes and plain errors', () => {
  assert.equal(describeError(new ApiError({ code: 'network', status: 0 })).title, USER_MESSAGES.network);
  assert.deepEqual(describeError(new ApiError({ code: 'network', status: 0 })).messages, []);
  assert.equal(describeError(new ApiError({ code: 'weird', message: 'x', status: 500 })).title, 'Something went wrong');
  assert.deepEqual(describeError(new Error('boom')).messages, ['boom']);
});

test('describeError accepts a raw error envelope (e.g. a failing chart)', () => {
  const d = describeError({ status: 'rejected', errors: [{ stage: 'validate', code: 'metric_unavailable', message: 'gone', suggestions: [] }] });
  assert.equal(d.title, USER_MESSAGES.metric_unavailable);
  assert.deepEqual(d.messages, ['gone']);
});

test('warningText prefers the server message', () => {
  assert.equal(warningText({ code: 'truncated', message: 'Showing the first 3 of 334 rows.' }), 'Showing the first 3 of 334 rows.');
  assert.equal(warningText({ code: 'truncated', message: '' }), USER_MESSAGES.truncated);
});
