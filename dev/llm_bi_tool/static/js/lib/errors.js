// User-facing titles for every code in contract/error_codes.json (errors and warnings).

export const USER_MESSAGES = {
  // request / validate
  malformed_request: 'Bad request',
  invalid_shape: "The request wasn't understood",
  unknown_metric: 'Unknown metric',
  unknown_dimension: 'Unknown dimension',
  metric_unavailable: 'Metric unavailable',
  too_many_dimensions: 'Too many breakdowns',
  incompatible_metrics: "These metrics can't be combined",
  no_join_path: "Can't split this metric that way",
  fanout_join: 'This split would double-count',
  unknown_filter_field: 'Filters can only use dimensions',
  bad_filter_values: 'Filter needs a different number of values',
  op_not_allowed_for_type: "That comparison doesn't fit this field",
  bad_value_type: 'Filter value has the wrong type',
  unknown_value: 'Value not found in the data',
  no_time_column: 'No time column for this metric',
  unknown_time_range: 'Unknown time range',
  invalid_time_range: 'Invalid time range',
  too_many_points: 'Too many points to chart',
  sort_field_not_selected: "Can't sort by that field",
  transform_invalid: "That calculation can't be applied",
  transform_needs_time: 'Period-over-period needs a time grain',
  // compile / guard / execute
  compile_error: "Couldn't build the query",
  guard_multiple_statements: 'Query blocked by a safety check',
  guard_not_select: 'Query blocked by a safety check',
  guard_forbidden: 'Query blocked by a safety check',
  guard_missing_limit: 'Query blocked by a safety check',
  guard_unknown_table: 'Query blocked by a safety check',
  guard_forbidden_function: 'Query blocked by a safety check',
  guard_explain_failed: 'Query blocked by a safety check',
  query_timeout: 'The query took too long',
  execution_error: 'Database error',
  // llm
  llm_unavailable: 'Assistant unavailable',
  llm_invalid_output: "The assistant couldn't answer that",
  // store
  report_not_found: 'Report not found',
  version_not_found: 'Version not found',
  chart_not_found: 'Chart not found',
  version_conflict: 'This report changed elsewhere',
  name_taken: 'Name already in use',
  // client-side
  network: "Can't reach the server",
  internal_error: 'Something went wrong',
  // warnings (stage: check)
  empty_result: 'No data for this range and filters.',
  truncated: 'Only the first rows are shown.',
  null_metric: 'Some values are missing (shown as —).',
  share_over_100: 'A share is above 100%.',
  duplicate_group_keys: 'Some groups appear more than once.',
  reconciliation_mismatch: "Group totals don't add up to the overall total.",
};

// err: an ApiError, a raw contract error envelope {status, errors}, or any Error.
export function describeError(err) {
  const list = err?.errors ?? null;
  if (Array.isArray(list)) {
    const code = list[0]?.code ?? err.code;
    return {
      title: USER_MESSAGES[code] ?? 'Something went wrong',
      messages: list.map((e) => e.message).filter(Boolean),
      suggestions: [...new Set(list.flatMap((e) => e.suggestions ?? []))],
    };
  }
  return { title: 'Something went wrong', messages: err?.message ? [err.message] : [], suggestions: [] };
}

export function warningText(w) {
  return w.message || USER_MESSAGES[w.code] || w.code;
}
