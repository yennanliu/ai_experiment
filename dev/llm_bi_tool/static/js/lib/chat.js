// Chat state (pure): request building and a reducer from chat events to UI items.
// The server is stateless, so each request carries the open report/chart and recent turns.

export const MAX_HISTORY = 20;

export function buildChatRequest(text, { report = null, chartId = null, history = [] } = {}) {
  const body = { text: text.trim() };
  if (report) body.context = { report_id: report.id, version: report.current_version, chart_id: chartId ?? null };
  const turns = (history ?? []).slice(-MAX_HISTORY).map(({ role, text: t }) => ({ role, text: t }));
  if (turns.length) body.history = turns;
  return body;
}

// Which UI a chat response needs.
export function kindOf(res) {
  if (res.preview) return 'preview';
  if (res.clarification) return 'clarify';
  if (res.confirm) return 'confirm';
  if (res.answer) return 'answer';
  if (res.intent === 'list' || res.reports) return 'reports';
  if (res.intent === 'open') return 'open';
  if (res.suggestions?.length) return 'suggestions';
  return 'message';
}

export function initialChatState() {
  return { items: [], pending: false, nextId: 1 };
}

const lastUserText = (items) => [...items].reverse().find((i) => i.role === 'user')?.text ?? null;

// items: {id, role: user|assistant, kind, text, response?, prompt?, suggestions?, resolved, note}
export function chatReducer(state, action) {
  const id = state.nextId;
  switch (action.type) {
    case 'send':
      return { ...state, pending: true, nextId: id + 1,
        items: [...state.items, { id, role: 'user', kind: 'text', text: action.text, resolved: null, note: null }] };
    case 'response': {
      const res = action.response;
      return { ...state, pending: false, nextId: id + 1,
        items: [...state.items, { id, role: 'assistant', kind: kindOf(res), text: res.message, response: res,
          prompt: lastUserText(state.items), resolved: null, note: null }] };
    }
    case 'error': {
      const e = action.error;
      return { ...state, pending: false, nextId: id + 1,
        items: [...state.items, { id, role: 'assistant', kind: 'error', title: e.title,
          text: e.messages.length ? e.messages.join(' ') : e.title, suggestions: e.suggestions ?? [],
          resolved: null, note: null }] };
    }
    case 'resolve':
      return { ...state, items: state.items.map((i) => (i.id === action.id
        ? { ...i, resolved: action.outcome, note: action.note ?? null } : i)) };
    default:
      return state;
  }
}
