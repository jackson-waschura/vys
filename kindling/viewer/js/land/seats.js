// Where each town stands. A cell has three places fit for a town (rivers.js `settle`); a town takes the first that no town
// of its cell held when it was founded, and keeps it as long as it lives. So a town never moves, and two never share.
/** sites: data.sites, {uid: {cell, founded_step, ended_step}}. -> Map uid -> number of the place, for `land.seat(number)`. */
export function seats(sites) {
  const by = new Map(), out = new Map(); for (const id in sites) { const s = sites[id], l = by.get(s.cell); if (l) l.push([+id, s]); else by.set(s.cell, [[+id, s]]); }
  for (const [cell, l] of by) { l.sort((a, b) => a[1].founded_step - b[1].founded_step || a[0] - b[0]); const held = []; for (const [id, s] of l) { let n = 0; while (n < 2 && held.some(h => h.n === n && (h.end == null || h.end > s.founded_step))) n++; for (let i = held.length - 1; i >= 0; i--) if (held[i].n === n) held.splice(i, 1); held.push({ n, end: s.ended_step }); out.set(id, cell * 3 + n); } }
  return out;
}
