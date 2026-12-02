// Button-driven editing of the open report (FR-1.7). Every save sends base_version.
import { h } from './dom.js';
import { ConflictError } from '../lib/api.js';
import {
  renameReport, removeChart, moveChart, setVizType, setChartTitle, VIZ_TYPES,
} from '../lib/report_edit.js';
import { openDialog, confirmDialog } from './confirm_dialog.js';
import { showError, showToast } from './toast.js';
import { describeError } from '../lib/errors.js';

const TYPE_LABELS = { line: 'Line', bar: 'Bar', pie: 'Pie', table: 'Table', kpi: 'KPI tile' };

export const summaryOf = (r) => ({
  id: r.id, name: r.name, current_version: r.current_version, chart_count: r.doc.charts.length,
  updated_at: r.updated_at, deleted_at: r.deleted_at,
});

export function createEditor({ api, store, getView, onDeleted, extraToolbar = () => null }) {
  const view = () => getView();

  function upsertSummary(r) {
    const s = summaryOf(r);
    const list = store.get('reports');
    const exists = list.some((x) => x.id === s.id);
    store.set('reports', exists ? list.map((x) => (x.id === s.id ? s : x)) : [s, ...list]);
  }

  // Save a new doc as the next version. Returns the saved report or null.
  async function save(doc, { source = 'ui', prompt = null } = {}) {
    const r = view().report;
    const body = { base_version: r.current_version, doc, source };
    if (prompt) body.prompt = prompt;
    try {
      const saved = await api.saveReport(r.id, body);
      upsertSummary(saved);
      view().show(saved);
      await view().refresh();
      return saved;
    } catch (e) {
      if (e instanceof ConflictError) {
        showToast({ title: 'This report changed elsewhere',
          messages: ['Your change was not saved. The latest version has been reloaded.'], kind: 'error' });
        await view().open(r.id);
      } else {
        showError(e);
      }
      return null;
    }
  }

  const edit = (fn) => save(fn(view().report.doc));

  async function rename() {
    const r = view().report;
    const values = await openDialog({ title: 'Rename report', confirmLabel: 'Save',
      fields: [{ name: 'name', label: 'Name', value: r.name }] });
    if (values && values.name.trim() !== r.name) await edit((d) => renameReport(d, values.name));
  }

  async function deleteReport() {
    const r = view().report;
    const ok = await confirmDialog({ title: 'Delete report', confirmLabel: 'Delete', danger: true,
      message: `Delete the report '${r.name}'? You can restore it from the trash.` });
    if (!ok) return;
    try {
      await api.deleteReport(r.id);
      store.set('reports', store.get('reports').filter((x) => x.id !== r.id));
      showToast({ title: `Deleted '${r.name}'`, messages: ['Restore it from the trash.'], kind: 'info' });
      onDeleted();
    } catch (e) {
      showError(e);
    }
  }

  async function newReport() {
    const created = await openDialog({ title: 'New report', confirmLabel: 'Create',
      fields: [{ name: 'name', label: 'Name', value: '' }],
      onSubmit: async ({ name }) => {
        if (!name.trim()) throw new Error('Enter a name.');
        try {
          return await api.createReport({ name: name.trim(), source: 'ui' });
        } catch (e) {
          throw new Error(describeError(e).messages.join(' ') || e.message);
        }
      } });
    if (!created) return null;
    upsertSummary(created);
    view().show(created);
    location.hash = `#/reports/${created.id}`;
    await view().refresh();
    return created;
  }

  async function removeChartConfirmed(chart) {
    const ok = await confirmDialog({ title: 'Remove chart', confirmLabel: 'Remove', danger: true,
      message: `Remove the chart '${chart.title}' from '${view().report.name}'?` });
    if (ok) await edit((d) => removeChart(d, chart.id));
  }

  async function editChart(chart) {
    const values = await openDialog({ title: 'Edit chart', confirmLabel: 'Save', fields: [
      { name: 'title', label: 'Title', value: chart.title },
      { name: 'type', label: 'Chart type', type: 'select', value: chart.viz_spec.type,
        options: VIZ_TYPES.map((t) => [t, TYPE_LABELS[t]]) }] });
    if (!values) return;
    let doc = view().report.doc;
    if (values.title.trim() !== chart.title) doc = setChartTitle(doc, chart.id, values.title);
    if (values.type !== chart.viz_spec.type) doc = setVizType(doc, chart.id, values.type);
    if (doc !== view().report.doc) await save(doc);
  }

  function toolbar() {
    return h('span', { class: 'toolbar' },
      extraToolbar(),
      h('button', { type: 'button', class: 'btn', onclick: rename }, 'Rename'),
      h('button', { type: 'button', class: 'btn', onclick: deleteReport }, 'Delete'));
  }

  function menuFor(chart) {
    const charts = view().report.doc.charts;
    const i = charts.findIndex((c) => c.id === chart.id);
    const items = [{ label: 'Edit chart', onSelect: () => editChart(chart) }];
    if (i > 0) items.push({ label: 'Move up', onSelect: () => edit((d) => moveChart(d, chart.id, -1)) });
    if (i < charts.length - 1) items.push({ label: 'Move down', onSelect: () => edit((d) => moveChart(d, chart.id, 1)) });
    items.push({ label: 'Remove chart', onSelect: () => removeChartConfirmed(chart) });
    return items;
  }

  return { save, newReport, rename, deleteReport, toolbar, menuFor, upsertSummary };
}
