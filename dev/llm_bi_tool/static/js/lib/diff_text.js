// Version diff (contract/schemas/diff.json) → display lines. The server writes each
// change's text; the client adds a kind label and never shows a blank line. Pure.

export const KIND_LABELS = {
  renamed: 'Renamed',
  description_changed: 'Description',
  chart_added: 'Added',
  chart_removed: 'Removed',
  chart_moved: 'Moved',
  chart_changed: 'Changed',
};

export function diffLine(change) {
  const label = KIND_LABELS[change.kind] ?? 'Changed';
  const text = change.text?.trim()
    ? change.text
    : `${label}${change.chart_id ? ` (${change.chart_id})` : ''}`;
  return { kind: change.kind, label, text };
}

export function diffLines(diff) {
  return diff.changes.length === 0
    ? [{ kind: 'none', label: '', text: 'No differences.' }]
    : diff.changes.map(diffLine);
}
