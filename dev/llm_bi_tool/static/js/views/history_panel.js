// Version history: list, compare two, view read-only, restore (FR-1.9).
import { h, setChildren } from './dom.js';
import { diffLines } from '../lib/diff_text.js';
import { ConflictError } from '../lib/api.js';
import { confirmDialog } from './confirm_dialog.js';
import { showError, showToast } from './toast.js';

const SOURCES = {
  ui: ['✎', 'Changed in the editor'],
  nl: ['💬', 'Changed by chat'],
  restore: ['↺', 'Restored from an earlier version'],
  upgrade: ['⬆', 'Upgraded to a new format'],
};

export function createHistory({ api, getView, onRestored = () => {} }) {
  let open = false;
  let slot = null;
  let versions = null;
  let currentVersion = null;
  let selected = new Set();
  let diffEl = null;

  const view = () => getView();

  function toggleButton() {
    return h('button', { type: 'button', class: 'btn', 'aria-expanded': String(open),
      onclick: () => { open = !open; view().rerenderHeader(); } }, 'History');
  }

  // Called by the report view each time it draws its header.
  function attach(panelSlot) {
    slot = panelSlot;
    if (open) load();
  }

  async function load() {
    const r = view().report;
    if (!slot || !r) return;
    selected = new Set();
    diffEl = null;
    setChildren(slot, panel(h('p', { class: 'loading', role: 'status' }, 'Loading history…')));
    try {
      const list = await api.versions(r.id);
      versions = list.versions;
      currentVersion = list.current_version;
      draw();
    } catch (e) {
      showError(e);
      setChildren(slot, panel(h('p', { class: 'chart-error' }, "Couldn't load the history.")));
    }
  }

  function panel(...children) {
    return h('section', { class: 'history', role: 'region', 'aria-label': 'Version history' },
      h('h2', { class: 'history__title' }, 'Version history'), ...children);
  }

  function draw() {
    const compareBtn = h('button', { type: 'button', class: 'btn btn--small', disabled: selected.size !== 2,
      onclick: compare }, 'Compare');
    const list = h('ol', { class: 'history__list' }, versions.map((v) => {
      const [icon, label] = SOURCES[v.source] ?? ['•', v.source];
      const checked = selected.has(v.version);
      const isCurrent = v.version === currentVersion;
      return h('li', { class: 'history__item' },
        h('input', { type: 'checkbox', 'aria-label': `Select version ${v.version} to compare`, checked,
          disabled: !checked && selected.size >= 2,
          onchange: (e) => { e.target.checked ? selected.add(v.version) : selected.delete(v.version); draw(); } }),
        h('div', { class: 'history__body' },
          h('div', { class: 'history__line' },
            h('span', { class: 'source-icon', role: 'img', 'aria-label': label, title: label,
              dataset: { source: v.source } }, icon),
            h('strong', { class: 'ver' }, `v${v.version}`),
            isCurrent && h('span', { class: 'badge' }, 'current'),
            v.model_changed && h('span', { class: 'badge badge--warning',
              title: 'Saved under older metric definitions' }, 'Definitions changed'),
            h('span', { class: 'muted history__time' }, v.created_at.slice(0, 16).replace('T', ' '))),
          v.change_summary && h('div', {}, v.change_summary),
          v.prompt && h('div', { class: 'muted history__prompt' }, `“${v.prompt}”`),
          h('div', { class: 'history__actions' },
            h('button', { type: 'button', class: 'btn btn--small', onclick: () => viewVersion(v.version) }, 'View'),
            !isCurrent && h('button', { type: 'button', class: 'btn btn--small',
              onclick: () => restore(v.version) }, 'Restore'))));
    }));
    diffEl = diffEl ?? h('div');
    setChildren(slot, panel(h('div', { class: 'history__toolbar' },
      h('span', { class: 'muted' }, 'Select two versions to compare.'), compareBtn), list, diffEl));
  }

  async function compare() {
    const [from, to] = [...selected].sort((a, b) => a - b);
    try {
      const diff = await api.diff(view().report.id, from, to);
      setChildren(diffEl, h('section', { class: 'diff', role: 'region', 'aria-label': 'Changes' },
        h('h3', {}, `Changes v${from} → v${to}`),
        h('ul', {}, diffLines(diff).map((l) => h('li', { dataset: { kind: l.kind } },
          l.label && h('span', { class: 'diff__kind' }, l.label), ' ', l.text)))));
    } catch (e) {
      showError(e);
    }
  }

  async function viewVersion(v) {
    try {
      const version = await api.getVersion(view().report.id, v);
      await view().showReadOnly(version);
    } catch (e) {
      showError(e);
    }
  }

  async function restore(v) {
    const ok = await confirmDialog({ title: 'Restore version', confirmLabel: 'Restore',
      message: `Restore version ${v}? This saves it as a new version; nothing in the history is lost.` });
    if (!ok) return;
    const r = view().report;
    try {
      const restored = await api.restoreVersion(r.id, v, r.current_version);
      onRestored(restored);
      view().show(restored);
      await view().refresh();
    } catch (e) {
      if (e instanceof ConflictError) {
        showToast({ title: 'This report changed elsewhere',
          messages: ['Nothing was restored. The latest version has been reloaded.'], kind: 'error' });
        await view().open(r.id);
      } else {
        showError(e);
      }
    }
  }

  return { toggleButton, attach, reload: load, get isOpen() { return open; } };
}
