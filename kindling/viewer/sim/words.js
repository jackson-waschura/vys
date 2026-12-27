// Ports of the plain words the recorder uses, so that a planet grown in the browser is told like a recorded one:
//   describeMaterial(props)          src/kindling/materials/words.py  describe_material
//   describeDesign(part, prof, L)    src/kindling/workshop/words.py   describe
//   describeAction(action)           src/kindling/god/spec.py         describe
// The tables come from the layout file. tests/test_web.py compares all three with Python.

/** n significant digits as a number, exact halves to even, as Python prints them. */
export function sig(x, n) {
  if (!Number.isFinite(x) || x === 0) return 0;
  const e = x.toExponential(n);                              // one digit more than wanted
  if (Number(e) === x && /5e/.test(e) && n > 0) {            // an exact half
    const [m, p] = e.split('e'), cut = m.replace(/\.?5$/, ''), odd = Number(cut.at(-1)) % 2;
    if (!odd) return Number(`${cut}e${p}`);
  }
  return Number(x.toPrecision(n));
}
/** No decimals, exact halves to even. */
export function whole(x) {
  const f = Math.floor(x), d = x - f;
  return String((d > .5 || (d === .5 && f % 2) ? f + 1 : f) + 0);
}
const fixed = (x, n) => { const k = 10 ** n, y = Math.abs(x) * k, exact = Number.isInteger(y * 2); return exact ? (Number(whole(y)) / k * Math.sign(x)).toFixed(n) : x.toFixed(n); };
const short = r => r !== 0 && Math.abs(r) < 1e-4 ? r.toExponential().replace(/e-(\d)$/, 'e-0$1') : String(r);
const commas = n => String(n).replace(/\B(?=(\d{3})+$)/g, ',');
const tens = x => String(Number(whole(x / 10)) * 10);
export const finite = v => { for (let i = 0; i < v.length; i++) if (!(Math.abs(v[i]) <= 1e30)) v[i] = Number.isNaN(v[i]) ? 0 : Math.sign(v[i]) * 1e30; return v; };

// ---- materials ----------------------------------------------------------------------------------------------------------------

const sg = (x, at, width) => 1 / (1 + Math.exp(-(x - at) / width));

function kindOf(p) {
  const org = sg(p.energy, 3, .6), met = (1 - org) * sg(p.conduct, .5, .035) * sg(p.toughness, .1, .025);
  const ore = (1 - org) * (1 - met) * sg(p.conduct, .16, .012) * sg(p.melt, 400, 60) * (1 - sg(p.toughness, .3, .03));
  if (org > .5) {
    if (p.melt < 60) return p.food > .02 ? 'drink' : p.ignite < 130 ? 'spirit' : p.tight > .15 ? 'oil' : 'liquid fuel';
    if (p.food > .02) return p.hardness < .35 && p.fibrous < .1 ? 'meal' : p.fibrous >= .1 ? 'meat' : 'grain';
    if (p.energy < 12 && p.density > 700 && p.toughness > .25 && p.fibrous > .1 && p.fibrous < .6) return 'straw-bound clay';
    if (p.fibrous > .5) return p.strength > 60 ? 'cord' : p.tight > .3 ? 'cloth' : 'fibre';
    if (p.fibrous > .15) return p.melt < 360 ? 'tarred cloth' : p.strength > 15 ? 'timber' : 'pulp';
    if (p.melt > 3000) return 'coal';
    return p.strength < 3 ? 'burnable dust' : 'burnable rock';
  }
  if (met > .5) return p.fibrous > .5 ? 'wire' : 'metal';
  if (p.melt < 60) return p.toxic > .5 ? 'acid' : 'liquid';
  if (p.strength < 6) {
    if (p.toughness > .2) return 'clay';
    return ore > .5 ? 'ore powder' : p.density < 950 && p.toxic < .5 ? 'ash' : p.melt > 500 && p.melt < 950 && p.toxic < .5 ? 'salt' : 'powder';
  }
  if (p.toughness > .3 && (p.strength > 150 || (p.strength > 6 && p.fibrous > .12 && p.fibrous < .5))) return 'composite';
  if (p.fibrous > .4) return 'mineral fibre';
  if (p.tight > .7 && p.toughness < .08) return ore < .5 ? 'glass' : 'slag glass';
  if (ore > .5) return 'ore';
  if (p.tight > .55) return 'fired ceramic';
  if (p.melt < 950 && p.hardness < 3.2) return 'salt';
  return 'stone';
}
const pick = (x, table, other) => table.find(([limit]) => x < limit)?.[1] ?? other;
const MASS = new Set(['glass', 'slag glass', 'timber', 'straw-bound clay', 'tarred cloth', 'grain', 'meat', 'burnable dust', 'pulp', 'cloth', 'fibre', 'coal', 'cord',
  'wire', 'mineral fibre', 'ore powder', 'ash', 'drink', 'spirit', 'oil', 'liquid fuel']);

/** row: the twelve numbers; keys: names.props. */
export function describeMaterial(row, keys) {
  const p = Object.fromEntries(keys.map((k, i) => [k, row[i]])), kind = kindOf(p), liquid = p.melt < 20, metal = kind === 'metal' || kind === 'wire';
  let adj = [];
  const tail = [];
  if (p.toxic > .3) adj.push(p.toxic > .7 ? 'deadly' : 'poisonous');
  if (!liquid && p.energy < 1 && p.strength > 6) adj.push(pick(p.hardness, [[2, 'very soft'], [3.5, 'soft'], [5.5, ''], [7.5, 'hard']], 'extremely hard'));
  if (!metal && p.toughness < .08 && p.strength > 6 && !kind.includes('glass')) adj.push('brittle');
  if (['metal', 'wire', 'timber', 'cord', 'stone', 'fired ceramic'].includes(kind))
    adj.push(p.toughness > .7 ? 'tough' : p.toughness < (metal ? .3 : .08) && !adj.includes('brittle') ? 'brittle' : '');
  if (metal) adj.push(pick(p.density, [[4200, 'light'], [9000, '']], 'heavy'));
  else if (p.energy < 1 && p.strength > 0) adj.push(pick(p.density, [[1500, 'light'], [4500, '']], 'heavy'));
  if (p.food > .02 && p.melt > 440 && p.melt < 700) adj.push('cooked');
  if (kind === 'coal') adj.push(p.toxic > .1 ? 'dirty' : 'clean');
  adj = adj.filter(Boolean).slice(0, 3);
  if (p.energy > 1) {
    if (p.energy > 41) tail.push('burns fiercely');
    else if (p.energy > 27) tail.push('burns very hot');
    else if (p.energy > 21) tail.push('burns hot');
    else if (p.energy < (kind === 'coal' ? 21 : 10) && p.food < .02) tail.push('burns feebly');
    if (p.ignite < 200) tail.push('catches fire at a touch');
    if (p.food > .02) tail.push(p.food > .28 ? 'feeds people well' : 'feeds people');
    if (p.fibrous > .5 && p.strength > 60) tail.push(p.strength > 130 ? 'bears a great pull' : 'bears a good pull');
    if (!liquid && p.tight > .5 && p.food < .02) tail.push('keeps water out');
    if (liquid && p.energy < 27 && p.food < .02 && p.ignite >= 200) tail.push('burns');
  } else {
    if (p.strength > 900) tail.push('carries enormous loads'); else if (p.strength > 380) tail.push('is very strong');
    if (liquid) { if (p.toxic > .5) tail.push('eats into soft stone and metal'); }
    else if (p.melt < 500) tail.push('melts over a campfire');
    else if (p.melt < 1000) tail.push('melts easily');
    else if (p.melt > 1850) tail.push(p.melt > 2300 ? 'shrugs off the hottest fires' : 'barely melts');
    if (kind === 'ore' || kind === 'ore powder') tail.push('hides metal');
    if (kind === 'clay') tail.push('hardens in a fire');
    if (p.tight > .6 && !metal && !liquid) tail.push('holds water');
    if (kind === 'metal' && p.tight < .6) tail.push('is full of holes');
    if (p.density < 1500 && kind !== 'ash' && !metal && p.conduct < .05 && p.strength > 3) tail.push('keeps heat in');
  }
  const head = [...adj, kind].join(' ');
  return (MASS.has(kind) ? head : `${'aeiou'.includes(head[0]) ? 'an' : 'a'} ${head}`) + (tail.length ? ' that ' + tail.slice(0, 2).join(' and ') : '');
}

// ---- machines -----------------------------------------------------------------------------------------------------------------

function amount(v, unit) {
  if (unit === 't' && v < 1) { v *= 1000; unit = 'kg'; }
  if (unit === 'kW' && v < 1) { v *= 1000; unit = 'W'; }
  if (unit === 'm3') v *= 1000;
  const r = sig(v, 2);
  return r >= 10 ? `${commas(Math.trunc(r))} ${unit}` : `${short(r)} ${unit}`;
}
const list = xs => xs.length === 1 ? xs[0] : `${xs.slice(0, -1).join(', ')} and ${xs.at(-1)}`;
const cap = s => s[0].toUpperCase() + s.slice(1);

/** part: 120 numbers; prof: {effect: 8x8 flat, mass, temp, fuel, power, crew, life, burst, ok}; L: the layout. */
export function describeDesign(part, prof, L) {
  const { does: DOES, where: WHERE, count: COUNT, unit: UNIT } = L.workshop, PARTS = L.names.parts, EFFECTS = L.names.effects, N = 8, eff = prof.effect;
  const count = n => COUNT[n] ?? String(n), at = (p, e) => eff[p * N + e], rows = [...Array(N).keys()];
  const kinds = PARTS.map(() => 0);
  let n = 0, mass = 0;
  for (const p of part) if (p > 0) { kinds[p]++; n++; }
  for (const m of prof.mass) mass += m;
  if (!n) return 'Nothing at all.';
  const top = PARTS.map((_, i) => i).filter(i => kinds[i]).sort((a, b) => kinds[b] - kinds[a] || a - b);
  const made = list([...top.slice(0, 5).map(i => `${count(kinds[i])} ${PARTS[i]}${kinds[i] > 1 ? 's' : ''}`),
    ...(top.length > 5 ? [`${count(top.slice(5).reduce((s, i) => s + kinds[i], 0))} more`] : [])]);
  const out = [`${cap(made)}, ${amount(mass / 1000, 't')}.`], { crew, life, burst, fuel, temp } = prof;
  const score = (p, e) => at(p, e) / UNIT[e], worth = (p, e) => score(p, e) / (e === 3 || e === 4 ? 1 + .9 * 9 : 1);
  const most = f => { let i = 0; for (let k = 1; k < N; k++) if (f(k) > f(i)) i = k; return i; };
  if (!prof.ok) {
    out.push(burst > .5 ? 'It bursts.' : life < 3 ? 'It shakes itself to pieces at once.' : rows.some(p => rows.some(e => score(p, e) > 1)) ? 'It does not hold together.' : 'It does nothing worth noticing.');
    return out.join(' ');
  }
  const best = e => Math.max(...rows.map(p => worth(p, e))), first = most(best), p = most(k => at(k, first) - 1e-6 * k);
  const also = rows.slice().sort((a, b) => worth(p, b) - worth(p, a) || a - b).filter(e => e !== first && score(p, e) > 1 && worth(p, e) > .05 * worth(p, first)).slice(0, 2);
  const q = rows.map(k => at(k, first) / at(p, first)), steady = Math.min(...q) > .85;
  const s = list([first, ...also].map(e => DOES[EFFECTS[e]][0].replace('{}', amount(at(p, e), DOES[EFFECTS[e]][1]))));
  out.push(`${cap(steady ? 'whatever the weather' : WHERE[p])} it ${s}` + (EFFECTS[first] === 'smelt' || also.includes(4) ? `, the charge reaching ${tens(temp[p])} C.` : '.'));
  if (!steady) {
    const river = Math.max(q[1], q[2]), wind = Math.max(q[3], q[4]), calm = q[0];
    if (calm < .05) {
      out.push(`It needs ${river > 5 * wind ? 'running water' : wind > 5 * river ? 'wind' : 'wind or running water'}.`);
      if (river > 5 * wind && q[1] < .02) out.push('A slow river will not move it.');
      if (wind > 5 * river && q[3] < .02) out.push('Only a gale moves it.');
    } else if (p) out.push(`With no river or wind it still manages ${whole(100 * calm)}% of that.`);
    if ((calm > .05 && q[6] < .5 * calm) || (calm < .05 && river > 5 * wind)) out.push('Frost stops it.');
  }
  if (Math.max(...fuel) > 1) out.push(`It burns ${amount(fuel[p] / 1000, 't')} of fuel a week.`);
  if (fuel[0] > 1 && !part.includes(PARTS.indexOf('handle')) && rows.some(e => EFFECTS[e] !== 'warm' && EFFECTS[e] !== 'smelt' && score(0, e) > 1))
    out.push('With nobody pushing and no wind or water, fire alone drives it.');
  const watts = Math.max(...prof.power);
  if (watts > 1) out.push(`Up to ${amount(watts / 1000, 'kW')} turns inside it.`);
  const hands = Number(whole(crew));
  out.push(crew < .4 ? 'Works almost untended.' : crew < .8 ? 'Needs someone now and then.' : `Needs ${count(hands)} ${hands > 1 ? 'people' : 'person'}.`);
  out.push(life > 104 ? `Lasts about ${whole(life / 52)} years.` : `Worn out in ${whole(Math.max(life, 1))} weeks.`);
  if (burst > .003) out.push(burst > .3 ? 'Very likely to burst.' : `It fails dangerously about once in ${amount(1 / burst, 'weeks')}.`);
  return out.join(' ');
}

// ---- what a god did -------------------------------------------------------------------------------------------------------------

const signed = (x, n) => (x < 0 || Object.is(x, -0) ? '-' : '+') + fixed(Math.abs(x), n);
const SAID = { d_temp: x => `the sun changed so that it will be ${signed(x, 1)} degrees`, sea_m: x => `the sea moved ${signed(x, 0)} m`, water: x => `sea now covers ${whole(x * 100)}%`,
  sun: x => `the sun set to ${fixed(x, 2)}`, tilt: x => `the axis leans ${whole(x)} degrees`, ecc: x => `the orbit stretched to ${fixed(x, 2)}`, year_scale: x => `a climate year lasts ${fixed(x, 1)} years`,
  uv: x => `dangerous light at ${fixed(x, 2)}`, day_hours: x => `a day lasts ${whole(x)} hours`, gravity: x => `gravity ${fixed(x, 1)} m/s2`, air: x => `air of ${fixed(x, 2)} kg/m3`,
  tectonics: x => `crust unrest ${fixed(x, 2)}` };

/** One plain sentence about a completed action. */
export function describeAction(a) {
  const r = ` within ${whole(a.radius_km ?? 0)} km`, m = () => whole(a.amount);
  if (a.type === 'climate') {
    const said = Object.entries(SAID).filter(([k]) => a[k] !== undefined && a[k] !== null && !((k === 'd_temp' || k === 'sea_m') && a[k] === 0)).map(([k, f]) => f(a[k]));
    return cap(said.join(', ') || 'nothing changed') + '.';
  }
  return ({ raise: () => `The ground rose by up to ${m()} m${r}.`, lower: () => `The ground sank by up to ${m()} m${r}.`, flood: () => `${m()} m of water stood in the low ground${r}.`,
    river: () => a.to_cell < 0 ? 'A channel opened from here to the sea.' : 'A channel opened across the land.', fault: () => `A piece of crust ${whole(2 * a.radius_km)} km across broke loose.`,
    ore: () => `${whole(Math.abs(a.amount))} kt of ore ${a.amount > 0 ? 'appeared' : 'vanished'}${r}.`, drought: () => `The ground dried out${r}.`, quake: () => `The crust was strained to breaking${r}.`,
    eruption: () => 'A volcano opened.', meteor: () => 'A rock fell from the sky.', plague: () => `Sickness broke out${r}.`, protect: () => `The land and its people were mended${r}.`,
    strike: () => a.uid >= 0 ? 'Lightning killed someone.' : 'Lightning struck.',
    inspire: () => `${a.uid >= 0 ? 'Someone' : 'Everyone' + r} became ${a.amount >= 0 ? 'more' : 'less'} ${{ wander: 'restless', teach: 'eager to teach' }[a.temper] ?? a.temper}.`,
    move: () => 'Someone was carried away' + (a.party ? `, with up to ${a.party} others.` : '.'), gift: () => 'A machine that nobody made was left in a field.' })[a.type]();
}
