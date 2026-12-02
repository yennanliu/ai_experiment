import { VERSION } from './lib/version.js';
import { createApi } from './lib/api.js';
import { createStore } from './lib/state.js';
import { renderShell } from './views/shell.js';
import { renderReportList } from './views/report_list.js';
import { showError } from './views/toast.js';

document.documentElement.dataset.version = VERSION;

const api = createApi((...a) => fetch(...a));
const store = createStore();
const areas = renderShell(document.getElementById('app'));

function routeReportId() {
  const m = location.hash.match(/^#\/reports\/(\d+)/);
  return m ? Number(m[1]) : null;
}

function drawList() {
  renderReportList(areas.sidebar, { reports: store.get('reports'), currentId: routeReportId() });
}

store.subscribe('reports', drawList);
window.addEventListener('hashchange', drawList);

async function loadReports() {
  try {
    const { reports } = await api.listReports();
    store.set('reports', reports);
  } catch (e) {
    showError(e);
  }
}

drawList();
loadReports();

export { api, store, areas };
