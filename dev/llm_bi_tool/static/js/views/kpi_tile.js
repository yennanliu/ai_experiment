import { h } from './dom.js';
import { kpiModel } from '../lib/kpi.js';

const ARROW = { up: '▲', down: '▼', flat: '■' };

export function renderKpiTile(result, viz) {
  const m = kpiModel(result, viz);
  return h('div', { class: 'kpi' },
    h('div', { class: 'kpi__label' }, m.label),
    h('div', { class: 'kpi__value' }, m.valueText),
    m.changeText && h('div', { class: `kpi__change kpi__change--${m.direction}` },
      `${ARROW[m.direction]} ${m.changeText} `,
      h('span', { class: 'muted' }, m.compareLabel ?? 'vs previous period',
        m.previousText ? ` (previous ${m.previousText})` : '')));
}
