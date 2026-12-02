// Metric catalog search (pure). Every word must match the name, description or an alias.

const haystack = (x) => [x.name, x.description, ...(x.aliases ?? [])].join(' ').toLowerCase();

function filterList(list, words) {
  const hits = list.filter((x) => words.every((w) => haystack(x).includes(w)));
  return [...hits.filter((x) => x.available !== false), ...hits.filter((x) => x.available === false)];
}

export function filterCatalog(catalog, query) {
  const words = String(query ?? '').toLowerCase().split(/\s+/).filter(Boolean);
  return { metrics: filterList(catalog.metrics ?? [], words), dimensions: filterList(catalog.dimensions ?? [], words) };
}
