// Tiny observable store for app state.

export function initialState() {
  return { reports: [], currentReport: null, currentChartId: null, chatHistory: [] };
}

const MAX_HISTORY = 20;

export function createStore(init = initialState()) {
  const state = { ...init };
  const byKey = new Map();
  const all = new Set();

  function notify(key, value, prev) {
    for (const fn of byKey.get(key) ?? []) fn(value, prev);
    for (const fn of all) fn(key, value, prev);
  }

  function setOne(key, value, changed) {
    if (!(key in state)) throw new Error(`unknown state key: ${key}`);
    const prev = state[key];
    if (Object.is(prev, value)) return;
    state[key] = value;
    changed.push([key, value, prev]);
  }

  return {
    get: (key) => (key === undefined ? { ...state } : state[key]),
    set(keyOrObj, value) {
      const changed = [];
      if (typeof keyOrObj === 'object') {
        for (const [k, v] of Object.entries(keyOrObj)) setOne(k, v, changed);
      } else {
        setOne(keyOrObj, value, changed);
      }
      for (const c of changed) notify(...c);
    },
    subscribe(keyOrFn, fn) {
      if (typeof keyOrFn === 'function') {
        all.add(keyOrFn);
        return () => all.delete(keyOrFn);
      }
      if (!byKey.has(keyOrFn)) byKey.set(keyOrFn, new Set());
      byKey.get(keyOrFn).add(fn);
      return () => byKey.get(keyOrFn).delete(fn);
    },
    addChatTurn(turn) {
      this.set('chatHistory', [...state.chatHistory, turn].slice(-MAX_HISTORY));
    },
  };
}
