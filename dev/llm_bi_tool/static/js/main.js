import { VERSION } from './lib/version.js';
import { createApi } from './lib/api.js';
import { createStore } from './lib/state.js';
import { renderShell } from './views/shell.js';
import { renderReportList } from './views/report_list.js';
import { createReportView } from './views/report_view.js';
import { showError } from './views/toast.js';

document.documentElement.dataset.version = VERSION;

const api = createApi((...a) => fetch(...a));
const store = createStore();
const areas = renderShell(document.getElementById('app'));
const reportView = createReportView(areas.canvas, { api, store });

function routeReportId() {
  const m = location.hash.match(/^#\/reports\/(\d+)/);
  return m ? Number(m[1]) : null;
}

function drawList() {
  renderReportList(areas.sidebar, { reports: store.get('reports'), currentId: routeReportId() });
}

function route() {
  drawList();
  const id = routeReportId();
  if (id === null) reportView.close();
  else if (reportView.report?.id !== id) reportView.open(id);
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

export { api, store, areas, reportView };
