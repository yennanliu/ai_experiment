// Value and date formatting. Pure; deterministic (en-US grouping).

export const NULL_TEXT = '—';
// Metric descriptions in the semantic layer are in TWD; query_result columns carry no unit.
export const CURRENCY_PREFIX = 'NT$';
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

const isNull = (v) => v === null || v === undefined;
const group = (n, decimals) =>
  n.toLocaleString('en-US', { minimumFractionDigits: decimals, maximumFractionDigits: decimals });

// Result columns, with time columns given the grain from resolved_time.
export function columnsOf(result) {
  const grain = result.resolved_time?.grain ?? null;
  return result.columns.map((c) => (c.role === 'time' && grain ? { ...c, grain } : c));
}

export function formatCompact(v) {
  if (isNull(v)) return NULL_TEXT;
  const abs = Math.abs(v);
  const sign = v < 0 ? '-' : '';
  for (const [div, suffix] of [[1e9, 'B'], [1e6, 'M'], [1e3, 'K']]) {
    if (abs >= div) {
      const x = abs / div;
      return `${sign}${x >= 100 ? Math.round(x) : Math.round(x * 10) / 10}${suffix}`;
    }
  }
  return `${sign}${group(abs, Number.isInteger(abs) ? 0 : 2)}`;
}

export function formatDate(value, grain) {
  if (isNull(value)) return NULL_TEXT;
  const m = String(value).match(/^(\d{4})-(\d{2})-(\d{2})/);
  if (!m) return String(value);
  const [, y, mo, d] = m;
  switch (grain) {
    case 'year': return y;
    case 'quarter': return `Q${Math.floor((Number(mo) - 1) / 3) + 1} ${y}`;
    case 'month': return `${MONTHS[Number(mo) - 1]} ${y}`;
    case 'week': return `Wk of ${y}-${mo}-${d}`;
    default: return `${y}-${mo}-${d}`;
  }
}

export function formatValue(v, col = {}, { compact = false } = {}) {
  if (isNull(v)) return NULL_TEXT;
  if (col.type === 'date') return formatDate(v, col.grain);
  if (typeof v !== 'number') return String(v);
  const sign = v < 0 ? '-' : '';
  const abs = Math.abs(v);
  switch (col.format) {
    case 'currency':
      return `${sign}${CURRENCY_PREFIX}${compact ? formatCompact(abs) : group(abs, abs >= 100 || Number.isInteger(abs) ? 0 : 2)}`;
    case 'percent':
      return `${sign}${group(abs * 100, 1)}%`;
    case 'integer':
      return compact ? formatCompact(v) : `${sign}${group(Math.round(abs), 0)}`;
    default:
      return compact ? formatCompact(v) : `${sign}${group(abs, Number.isInteger(abs) ? 0 : 2)}`;
  }
}

export function filterText(f) {
  const vals = f.values ?? [];
  switch (f.op) {
    case 'is null': return `${f.field} is empty`;
    case 'between': return `${f.field} between ${vals[0]} and ${vals[1]}`;
    case 'in': case 'not in': return `${f.field} ${f.op} (${vals.join(', ')})`;
    default: return `${f.field} ${f.op} ${vals[0]}`;
  }
}
