// Small DOM helpers: h('div', {class: 'x', onclick}, child, 'text', …)
export function h(tag, attrs = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs ?? {})) {
    if (v === false || v === null || v === undefined) continue;
    if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'class') el.className = v;
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? '' : v);
  }
  append(el, children);
  return el;
}

const keep = (c) => c !== null && c !== undefined && c !== false;

function append(el, children) {
  for (const c of children.flat(Infinity)) {
    if (keep(c)) el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}

// Like el.replaceChildren, but skips null/undefined/false (as h() does).
export function setChildren(el, ...children) {
  el.replaceChildren();
  append(el, children);
}
