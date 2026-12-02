import { VERSION } from './lib/version.js';
import { createApi } from './lib/api.js';
import { createStore } from './lib/state.js';
import { h } from './views/dom.js';
import { renderShell } from './views/shell.js';
import { renderReportList } from './views/report_list.js';
import { createReportView } from './views/report_view.js';
import { createEditor } from './views/report_toolbar.js';
import { createHistory } from './views/history_panel.js';
import { createChatPanel } from './views/chat_panel.js';
import { renderCatalog } from './views/catalog.js';
import { renderTrash } from './views/trash.js';
import { showError } from './views/toast.js';

document.documentElement.dataset.version = VERSION;

const api = createApi((...a) => fetch(...a));
const store = createStore();
const areas = renderShell(document.getElementById('app'));

let reportView;
const editor = createEditor({
  api, store, getView: () => reportView,
  onDeleted: () => { location.hash = '#/'; },
  extraToolbar: () => history.toggleButton(),
});
const history = createHistory({
  api, getView: () => reportView,
  onRestored: (r) => editor.upsertSummary(r),
});
reportView = createReportView(areas.canvas, {
  api, store, toolbar: () => editor.toolbar(), menuFor: (c) => [...editor.menuFor(c),
    { label: 'Ask in chat', onSelect: () => chat.askAbout(c.id) },
    { label: 'Download CSV', onSelect: () => downloadCsv(c) }],
  afterHeader: (_report, slot) => history.attach(slot),
});

const chat = createChatPanel(areas.chat, {
  api, store, getView: () => reportView, editor,
  onDeleted: () => { location.hash = '#/'; },
});

// Fetch through the API (errors become toasts), then save the text as a file.
async function downloadCsv(chart) {
  const report = reportView.report;
  try {
    const csv = await api.chartCsv(report.id, chart.id);
    const url = URL.createObjectURL(new Blob([csv], { type: 'text/csv;charset=utf-8' }));
    const a = h('a', { href: url, download: `${chart.title || chart.id}.csv`, hidden: true });
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  } catch (e) {
    showError(e);
  }
}

function parseRoute() {
  const m = location.hash.match(/^#\/reports\/(\d+)/);
  if (m) return { name: 'report', id: Number(m[1]) };
  if (location.hash.startsWith('#/trash')) return { name: 'trash' };
  if (location.hash.startsWith('#/catalog')) return { name: 'catalog' };
  return { name: 'home' };
}

function drawList() {
  const r = parseRoute();
  renderReportList(areas.sidebar, {
    reports: store.get('reports'),
    currentId: r.name === 'report' ? r.id : null,
    extra: h('div', { class: 'sidebar__actions' },
      h('button', { type: 'button', class: 'btn btn--primary', onclick: () => editor.newReport() }, 'New report'),
      h('a', { href: '#/catalog', class: 'sidebar__link', 'aria-current': r.name === 'catalog' ? 'page' : false }, 'Metric catalog'),
      h('a', { href: '#/trash', class: 'sidebar__link', 'aria-current': r.name === 'trash' ? 'page' : false }, 'Trash')),
  });
}

function route() {
  drawList();
  const r = parseRoute();
  if (r.name === 'report') {
    if (reportView.report?.id !== r.id) reportView.open(r.id);
  } else if (r.name === 'catalog') {
    reportView.close();
    renderCatalog(areas.canvas, { api, onAsk: (m) => chat.prefill(`Show me ${m.name} `) });
  } else if (r.name === 'trash') {
    reportView.close();
    renderTrash(areas.canvas, { api, store });
  } else {
    reportView.close();
  }
}

store.subscribe('reports', drawList);
window.addEventListener('hashchange', route);

async function loadReports() {
  try {
    const { reports } = await api.listReports();
    store.set('reports', reports);
  } catch (e) {
    showError(e);
  }
}

route();
loadReports();

export { api, store, areas, reportView, editor, history, chat };
