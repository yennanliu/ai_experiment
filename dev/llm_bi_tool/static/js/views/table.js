import { h } from './dom.js';
import { columnsOf, formatValue } from '../lib/format.js';

export function renderTable(result) {
  const cols = columnsOf(result);
  const num = (c) => (c.role === 'metric' || c.role === 'transform' ? 'num' : '');
  return h('div', { class: 'table-wrap' },
    h('table', { class: 'result-table' },
      h('thead', {}, h('tr', {}, cols.map((c) => h('th', { scope: 'col', class: num(c) }, c.label ?? c.name)))),
      h('tbody', {}, result.rows.map((row) =>
        h('tr', {}, row.map((v, i) => h('td', { class: num(cols[i]) }, formatValue(v, cols[i]))))))));
}
