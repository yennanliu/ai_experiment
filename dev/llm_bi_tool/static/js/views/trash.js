// Deleted reports, with Restore.
import { h, setChildren } from './dom.js';
import { showError, showToast } from './toast.js';
import { summaryOf } from './report_toolbar.js';

export async function renderTrash(el, { api, store }) {
  setChildren(el, h('h1', {}, 'Trash'), h('p', { class: 'loading', role: 'status' }, 'Loading…'));
  let reports;
  try {
    ({ reports } = await api.listReports({ deleted: true }));
  } catch (e) {
    showError(e);
    setChildren(el, h('h1', {}, 'Trash'), h('p', { class: 'chart-error' }, "Couldn't load the trash."));
    return;
  }
  const list = h('ul', { class: 'trash-list' });
  const draw = () => {
    setChildren(list, reports.map((r) => h('li', { class: 'trash-item' },
      h('span', {}, h('strong', {}, r.name),
        h('span', { class: 'muted' }, ` · deleted ${String(r.deleted_at).slice(0, 10)}`)),
      h('button', { type: 'button', class: 'btn', onclick: () => restore(r) }, 'Restore'))));
    if (reports.length === 0) setChildren(el, h('h1', {}, 'Trash'), h('p', { class: 'muted' }, 'Trash is empty.'));
  };
  async function restore(r) {
    try {
      const restored = summaryOf(await api.undeleteReport(r.id));
      reports = reports.filter((x) => x.id !== r.id);
      store.set('reports', [restored, ...store.get('reports').filter((x) => x.id !== restored.id)]);
      showToast({ title: `Restored '${restored.name}'`, kind: 'info' });
      draw();
    } catch (e) {
      showError(e);
    }
  }
  setChildren(el, h('h1', {}, 'Trash'), list);
  draw();
}
