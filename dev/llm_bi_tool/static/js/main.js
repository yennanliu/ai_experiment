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
  api, store, toolbar: () => editor.toolbar(), menuFor: (c) => [...editor.menuFor(c), { label: 'Ask in chat', onSelect: () => chat.askAbout(c.id) }],
  afterHeader: (_report, slot) => history.attach(slot),
});

const chat = createChatPanel(areas.chat, {
  api, store, getView: () => reportView, editor,
  onDeleted: () => { location.hash = '#/'; },
});

function parseRoute() {
  const m = location.hash.match(/^#\/reports\/(\d+)/);
  if (m) return { name: 'report', id: Number(m[1]) };
  if (location.hash.startsWith('#/trash')) return { name: 'trash' };
  return { name: 'home' };
}

function drawList() {
  const r = parseRoute();
  renderReportList(areas.sidebar, {
    reports: store.get('reports'),
    currentId: r.name === 'report' ? r.id : null,
    extra: h('div', { class: 'sidebar__actions' },
      h('button', { type: 'button', class: 'btn btn--primary', onclick: () => editor.newReport() }, 'New report'),
      h('a', { href: '#/trash', class: 'sidebar__link', 'aria-current': r.name === 'trash' ? 'page' : false }, 'Trash')),
  });
}

function route() {
  drawList();
  const r = parseRoute();
  if (r.name === 'report') {
    if (reportView.report?.id !== r.id) reportView.open(r.id);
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
