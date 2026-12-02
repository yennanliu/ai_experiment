import { h } from './dom.js';

// Three areas: report list (sidebar), canvas (main), chat panel (aside).
export function renderShell(root) {
  const sidebar = h('nav', { class: 'sidebar', 'aria-label': 'Reports' });
  const canvas = h('main', { class: 'canvas', id: 'canvas' });
  const chat = h('aside', { class: 'chat', 'aria-label': 'Chat' });
  root.replaceChildren(
    h('header', { class: 'topbar' }, h('span', { class: 'brand' }, 'LLM BI')),
    h('div', { class: 'layout' }, sidebar, canvas, chat));
  return { sidebar, canvas, chat };
}
