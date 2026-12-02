// Chat panel: send messages, show replies, previews, clarifications and confirmations.
import { h, setChildren } from './dom.js';
import { buildChatRequest, chatReducer, initialChatState } from '../lib/chat.js';
import { describeError } from '../lib/errors.js';
import { ConflictError } from '../lib/api.js';
import { renderPreviewCard } from './preview_card.js';
import { renderTable } from './table.js';
import { renderDetails } from './details_drawer.js';
import { confirmDialog } from './confirm_dialog.js';
import { showError, showToast } from './toast.js';
import { removeChart } from '../lib/report_edit.js';

export function createChatPanel(el, { api, store, getView, editor, onDeleted = () => {} }) {
  let state = initialChatState();
  const rendered = new Map(); // item id → [item, element]
  const view = () => getView();

  const logEl = h('div', { class: 'chat__log', role: 'log', 'aria-label': 'Conversation', 'aria-live': 'polite' });
  const contextEl = h('div');
  const statusEl = h('div');
  const input = h('textarea', { id: 'chat-input', class: 'chat__input', rows: 3, placeholder: 'Ask about your data…',
    onkeydown: (e) => {
      if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
    } });
  const sendBtn = h('button', { type: 'submit', class: 'btn btn--primary' }, 'Send');
  const form = h('form', { class: 'chat__form', onsubmit: (e) => { e.preventDefault(); submit(); } },
    h('label', { for: 'chat-input', class: 'visually-hidden' }, 'Message'), input, sendBtn);
  setChildren(el, h('h2', { class: 'chat__title' }, 'Chat'), logEl, contextEl, statusEl, form);

  function dispatch(action) {
    state = chatReducer(state, action);
    draw();
  }

  function draw() {
    for (const item of state.items) {
      const prev = rendered.get(item.id);
      if (prev && prev[0] === item) continue;
      const node = renderItem(item);
      if (prev) prev[1].replaceWith(node); else logEl.append(node);
      rendered.set(item.id, [item, node]);
    }
    input.disabled = state.pending;
    sendBtn.disabled = state.pending;
    setChildren(statusEl, state.pending && h('p', { class: 'chat__status muted', role: 'status' }, 'Thinking…'));
    logEl.scrollTop = logEl.scrollHeight;
    if (!state.pending && document.activeElement === document.body) input.focus();
  }

  function drawContext() {
    const report = store.get('currentReport');
    const chartId = store.get('currentChartId');
    const chart = report?.doc.charts.find((c) => c.id === chartId);
    setChildren(contextEl, chart && h('div', { class: 'chat__context' },
      h('span', {}, `About: ${chart.title}`),
      h('button', { type: 'button', class: 'icon-btn', 'aria-label': 'Clear chart context',
        onclick: () => store.set('currentChartId', null) }, '×')));
  }

  const chip = (label, onclick) => h('button', { type: 'button', class: 'chip', onclick }, label);
  const fill = (text) => { input.value = text; input.focus(); };

  function renderItem(item) {
    const base = { class: `chat-msg chat-msg--${item.role}${item.kind === 'error' ? ' chat-msg--error' : ''}`,
      dataset: { role: item.role, kind: item.kind } };
    if (item.role === 'user') return h('div', base, item.text);
    const res = item.response;
    switch (item.kind) {
      case 'preview':
        return h('div', base, renderPreviewCard(item, {
          onSave: () => savePreview(item),
          onDiscard: () => dispatch({ type: 'resolve', id: item.id, outcome: 'discarded', note: 'Discarded. Nothing was saved.' }),
        }));
      case 'clarify':
        return h('div', base, h('p', {}, res.clarification.question),
          !item.resolved && h('div', { class: 'chips' }, res.clarification.options.map((o) => chip(o, () => {
            dispatch({ type: 'resolve', id: item.id, outcome: 'answered', note: o });
            send(o);
          }))));
      case 'suggestions':
        return h('div', base, h('p', {}, item.text),
          h('div', { class: 'chips' }, res.suggestions.map((s) => chip(s, () => fill(`Show me ${s}`)))));
      case 'error':
        return h('div', base, h('p', {}, item.text),
          item.suggestions.length > 0 && h('div', { class: 'chips' },
            item.suggestions.map((s) => chip(s, () => fill(`Show me ${s}`)))));
      case 'answer':
        return h('div', base, h('p', {}, item.text), renderTable(res.answer), renderDetails(res.answer));
      case 'reports':
        return h('div', base, h('p', {}, item.text),
          h('ul', { class: 'chat__reports' }, (res.reports ?? []).map((r) =>
            h('li', {}, h('a', { href: `#/reports/${r.id}` }, r.name)))));
      case 'confirm':
        return h('div', base, h('p', {}, item.text), item.note && h('p', { class: 'muted', role: 'status' }, item.note));
      default:
        return h('div', base, h('p', {}, item.text));
    }
  }

  function submit() {
    const text = input.value;
    if (!text.trim() || state.pending) return;
    input.value = '';
    send(text);
  }

  async function send(text) {
    const t = text.trim();
    if (!t || state.pending) return;
    const body = buildChatRequest(t, { report: store.get('currentReport'), chartId: store.get('currentChartId'),
      history: store.get('chatHistory') });
    dispatch({ type: 'send', text: t });
    store.addChatTurn({ role: 'user', text: t });
    let res;
    try {
      res = await api.chat(body);
    } catch (e) {
      dispatch({ type: 'error', error: describeError(e) });
      return;
    }
    dispatch({ type: 'response', response: res });
    store.addChatTurn({ role: 'assistant', text: res.message });
    const item = state.items.at(-1);
    if (item.kind === 'confirm') await confirmAction(item);
    else if (item.kind === 'open' && res.open_report_id) location.hash = `#/reports/${res.open_report_id}`;
  }

  async function showSaved(saved) {
    editor.upsertSummary(saved);
    if (view().report?.id === saved.id) {
      view().show(saved);
      await view().refresh();
    } else {
      view().show(saved);
      location.hash = `#/reports/${saved.id}`;
      await view().refresh();
    }
  }

  async function savePreview(item) {
    const p = item.response.preview;
    const prompt = item.prompt ?? undefined;
    try {
      let saved;
      if (p.target_report_id == null) {
        const body = { name: p.doc.name };
        if (p.doc.description) body.description = p.doc.description;
        Object.assign(body, { charts: p.doc.charts, source: 'nl' });
        if (prompt) body.prompt = prompt;
        saved = await api.createReport(body);
      } else {
        const body = { base_version: p.base_version, doc: p.doc, source: 'nl' };
        if (prompt) body.prompt = prompt;
        saved = await api.saveReport(p.target_report_id, body);
      }
      dispatch({ type: 'resolve', id: item.id, outcome: 'saved', note: `Saved as version ${saved.version}.` });
      await showSaved(saved);
    } catch (e) {
      if (e instanceof ConflictError) {
        dispatch({ type: 'resolve', id: item.id, outcome: 'failed',
          note: 'Not saved: the report changed elsewhere. Ask again for a new preview.' });
        showToast({ title: 'This report changed elsewhere',
          messages: ['Nothing was saved. The latest version has been reloaded.'], kind: 'error' });
        if (view().report?.id === p.target_report_id) await view().open(p.target_report_id);
      } else {
        showError(e);
      }
    }
  }

  async function confirmAction(item) {
    const c = item.response.confirm;
    const resolve = (outcome, note) => dispatch({ type: 'resolve', id: item.id, outcome, note });
    const isChart = c.action === 'delete_chart';
    const ok = await confirmDialog({ title: isChart ? 'Remove chart' : 'Delete report',
      confirmLabel: isChart ? 'Remove' : 'Delete', danger: true, message: item.text });
    if (!ok) { resolve('cancelled', 'Cancelled. Nothing was changed.'); return; }
    try {
      if (isChart) {
        const report = view().report?.id === c.report_id ? view().report : await api.getReport(c.report_id);
        const body = { base_version: report.current_version, doc: removeChart(report.doc, c.chart_id), source: 'nl' };
        if (item.prompt) body.prompt = item.prompt;
        const saved = await api.saveReport(c.report_id, body);
        resolve('done', `Removed '${c.name}'. Saved as version ${saved.version}.`);
        await showSaved(saved);
      } else {
        await api.deleteReport(c.report_id);
        store.set('reports', store.get('reports').filter((r) => r.id !== c.report_id));
        resolve('done', `Deleted '${c.name}'. Restore it from the trash.`);
        if (view().report?.id === c.report_id) onDeleted();
      }
    } catch (e) {
      resolve('failed', 'Not done.');
      if (e instanceof ConflictError) {
        showToast({ title: 'This report changed elsewhere', messages: ['Nothing was changed.'], kind: 'error' });
        if (view().report?.id === c.report_id) await view().open(c.report_id);
      } else {
        showError(e);
      }
    }
  }

  // Context: the chart chip follows the open report.
  let lastReportId = null;
  store.subscribe('currentReport', (r) => {
    if ((r?.id ?? null) !== lastReportId) {
      lastReportId = r?.id ?? null;
      if (store.get('currentChartId') !== null) store.set('currentChartId', null);
    }
    drawContext();
  });
  store.subscribe('currentChartId', drawContext);

  function askAbout(chartId) {
    store.set('currentChartId', chartId);
    input.focus();
  }

  draw();
  return { send, askAbout, prefill: fill, get state() { return state; }, input };
}
