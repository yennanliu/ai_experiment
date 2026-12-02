// Modal dialogs on <dialog>: focus is kept inside, Esc cancels, focus returns to the opener.
import { h } from './dom.js';

let seq = 0;

// fields: [{name, label, type: 'text'|'select', value, options: [[value, label]]}]
// onSubmit(values) may throw/reject to keep the dialog open and show the error.
export function openDialog({ title, message = null, fields = [], confirmLabel = 'OK', danger = false,
  onSubmit = (v) => v }) {
  return new Promise((resolve) => {
    const id = `dlg-${++seq}`;
    const opener = document.activeElement;
    const errorEl = h('p', { class: 'dialog__error', role: 'alert', hidden: true });
    const inputs = {};
    const fieldEls = fields.map((f) => {
      const fid = `${id}-field-${f.name}`;
      const input = f.type === 'select'
        ? h('select', { id: fid, name: f.name }, f.options.map(([v, l]) =>
          h('option', { value: v, selected: v === f.value }, l)))
        : h('input', { id: fid, name: f.name, type: 'text', value: f.value ?? '', required: true,
          autocomplete: 'off' });
      inputs[f.name] = input;
      return h('div', { class: 'field' }, h('label', { for: fid }, f.label), input);
    });
    const cancelBtn = h('button', { type: 'button', class: 'btn', onclick: () => finish(null) }, 'Cancel');
    const okBtn = h('button', { type: 'submit', class: `btn ${danger ? 'btn--danger' : 'btn--primary'}` }, confirmLabel);
    const form = h('form', { method: 'dialog', class: 'dialog__form', onsubmit: async (e) => {
      e.preventDefault();
      const values = Object.fromEntries(Object.entries(inputs).map(([k, el]) => [k, el.value]));
      okBtn.disabled = true;
      try {
        const out = await onSubmit(values);
        finish(out ?? values);
      } catch (err) {
        errorEl.hidden = false;
        errorEl.textContent = err?.message || 'Something went wrong';
        okBtn.disabled = false;
      }
    } },
    h('h2', { id: `${id}-title`, class: 'dialog__title' }, title),
    message && h('p', { class: 'dialog__message' }, message),
    fieldEls, errorEl,
    h('div', { class: 'dialog__actions' }, cancelBtn, okBtn));
    const dialog = h('dialog', { class: 'dialog', 'aria-labelledby': `${id}-title` }, form);
    dialog.addEventListener('cancel', (e) => { e.preventDefault(); finish(null); });
    // showModal() makes the page inert, but Tab can still leave for the browser UI: wrap it.
    dialog.addEventListener('keydown', (e) => {
      if (e.key !== 'Tab') return;
      const items = [...dialog.querySelectorAll('button, input, select, textarea, [href]')]
        .filter((x) => !x.disabled && !x.hidden);
      if (items.length === 0) return;
      const first = items[0];
      const last = items.at(-1);
      if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
      else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    });

    let done = false;
    function finish(value) {
      if (done) return;
      done = true;
      dialog.close();
      dialog.remove();
      if (opener && document.contains(opener)) opener.focus();
      resolve(value);
    }

    document.body.append(dialog);
    dialog.showModal();
    (fieldEls.length ? Object.values(inputs)[0] : danger ? cancelBtn : okBtn).focus();
  });
}

export async function confirmDialog({ title, message, confirmLabel = 'OK', danger = false }) {
  return (await openDialog({ title, message, confirmLabel, danger })) !== null;
}
