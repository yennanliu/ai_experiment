import { h } from './dom.js';
import { describeError } from '../lib/errors.js';

function region() {
  let el = document.getElementById('toasts');
  if (!el) {
    el = h('div', { id: 'toasts', class: 'toasts' });
    document.body.append(el);
  }
  return el;
}

export function showToast({ title, messages = [], suggestions = [], kind = 'error', onSuggestion } = {}) {
  const close = () => toast.remove();
  const toast = h('div', { class: `toast toast--${kind}`, role: kind === 'error' ? 'alert' : 'status' },
    h('div', { class: 'toast__body' },
      h('strong', { class: 'toast__title' }, title),
      messages.map((m) => h('p', { class: 'toast__message' }, m)),
      suggestions.length > 0 && h('div', { class: 'toast__suggestions' }, 'Try: ',
        suggestions.map((s) => (onSuggestion
          ? h('button', { class: 'chip', type: 'button', onclick: () => { onSuggestion(s); close(); } }, s)
          : h('span', { class: 'chip' }, s))))),
    h('button', { class: 'toast__close', type: 'button', 'aria-label': 'Dismiss', onclick: close }, '×'));
  region().append(toast);
  if (kind !== 'error') setTimeout(close, 4000);
  return toast;
}

export function showError(err, opts = {}) {
  return showToast({ ...describeError(err), kind: 'error', ...opts });
}
