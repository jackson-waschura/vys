# Kindling contracts

Read `src/kindling/core/*.py` first: `state.py` (whole world), `names.py` (every index), `config.py` (sizes).
Those files are frozen. If one is wrong, say so in your final report; do not edit it.

## What this is

A planet generated from a dozen causes. People on it survive by inventing machines out of blocks. **Nobody writes a
tech tree or a named machine.** We write parts, materials and physics. Four tests decide success:
1. A people builds a useful machine that nobody designed. 2. Two planets grow different industries for visible reasons.
3. A boom or collapse can be traced to one person, truthfully. 4. One continuous zoom from planet to turning gear.

## House rules

- Work only in the paths you own (your prompt lists them). No git commands. No new dependencies without saying so.
- Simulation code is pure JAX: fixed shapes, no Python loops over cells/people/sites, no host callbacks in `step`.
  Everything must run under `jax.jit` with `cfg` static, on CPU here and CUDA later.
- **Replays are bit-identical.** Randomness only from the `key` you are given. Every float scatter-add goes through
  `core.det.segsum`. No float `.at[].add` with possibly repeated indices. Sorts are stable.
- Guard against NaN/inf; clamp state to its documented range. Never divide by a raw population or stock.
- Write only the fields you OWN (see `state.py`), plus those marked "add".
- Honest names and honest numbers: physical units as documented. A comment only where the reason is not obvious.
- Tests: `tests/test_<module>.py`, whole file under 60 s using tier "test" or "small". Use
  `.venv/bin/python -m pytest tests/test_x.py`. The machine has 4 cores shared by many agents: prefix heavy commands
  with `nice`, never run more than one heavy process at once, set `JAX_COMPILATION_CACHE_DIR=/home/user/vys/kindling/.jax_cache`.
- Nothing in tests or docs may claim a result you did not measure. GPU speed cannot be measured here.

## Simulation modules

Each package's `__init__.py` exports:

```python
def init(w: World, cfg: Cfg, g: Grid) -> World          # fill in owned fields; deterministic from w.key
def step(w: World, cfg: Cfg, g: Grid, key) -> World     # one week, jit-able
```

Order in `world.step`: events cleared -> `nature` -> `people` -> `economy` -> `lead` -> `invent`.
`init` order: `planet` -> `materials` -> `nature` -> `people` -> `economy` -> `lead` -> `invent`.

| Package | Job |
| --- | --- |
| `planet` | `causes_from_seed(seed, **override)`, `init`: height, plates, ore, rivers (`down`), soil from causes. `drafts(key, n, cfg_small)` -> many rough planets in one vmap + interest scores + `describe(causes, summary)` one-line text. `reroute(land, g)` recompute rivers after god edits. |
| `materials` | `init`: living + rolled mineral properties. `react(pa, pb, frac, process, temp, key) -> props` the law of what processes make. `discover(w, a, b, process, temp) -> (w, slot)` find or fill a slot (deterministic, fixed shape). `describe_material(props) -> str` (plain words such as "a soft heavy metal that melts easily"). |
| `workshop` | `evaluate(design, mats: Mats, causes: Causes) -> Profile`, vmap-friendly, single design in, single profile out. `describe(design, profile) -> str` from what was measured. `random_design(key, avail)`, `is_valid(design)`. |
| `invent` | `mutate`, `join`, learned proposer, per-site need-driven rounds of `cfg.protos` prototypes, library admission/eviction, spread of know-how, naming rules. |
| `nature` | Weekly climate from causes (orbit, tilt, year_scale, latitude, height, sea), water routing, snow/ice, soil, forest, game, crops, fire, quakes, eruptions, sickness, storms, uv. |
| `people` | Birth, death, ageing, hunger, cold, illness, migration, founding sites, inheritance of temper/skill/folk, learning by doing, `labour` per site. |
| `lead` | Who follows whom, span of control, trust, succession, leaders' `plan` (learned policy vs. fixed split baseline), jobs from plans, raids, splits, `rank`, `root`. |
| `economy` | Production from labour + machines, building/wearing machines, smelting and new materials, houses, heating, links/paths/roads, trade by `value` differences, pollution, `want`. |
| `world` | `create(cfg, seed, causes=None)`, `step`, `run(w, cfg, n)` (lax.scan returning events), `founders`. |
| `history` | Recorder, checkpoints, exact replay, branches, `Recording` reader. Format below. |
| `watcher` | Event ranking by surprise, text of events, causal links, `why(event)`, counterfactual reruns with an ensemble. |
| `god` | `apply(w, cfg, g, action: dict) -> World`; actions listed below. |
| `server` | aiohttp: serves the viewer, live simulation, scrubbing requests, god actions. |

**World coupling, in plain terms.** Machines reach the world only through `Profile.effect`, `temp`, `fuel`, `crew`,
`mass`, `life`, `burst`. A site blends the probes in `names.PROBES` nearest to its actual water speed, wind and
temperature (use `workshop.blend(profile, speed, wind, temp)`), so a frozen river really does stop a water machine.
Effects: crush raises food from grain and makes ore workable; cut multiplies wood, harvest and stone; lift irrigates dry
farms and drains mines; warm heats homes; smelt turns ore/charge into new materials when `temp` beats their melting
point; haul lowers trade cost and speeds building; press and spin raise output of goods, tools and clothing.

**Event subjects.** `a`/`b`: invention, first_of_kind = design id / inventor uid; machine_* = design id / site uid;
knowhow_lost = design id / last knower uid; leader_rises, leader_dies = person uid / site uid; split, merge, raid,
conquest = person uid of the two tree roots; new_material = material slot / site uid; site_* , famine, cold_deaths,
epidemic, mine_dry, pop_record, collapse = site uid / -1; trade_opened = the two site uids; natural events = -1 / -1.
`mag` is 0..1 importance within its kind (deaths / population, etc.).

**God actions** (`{"type": ..., "cell": int, "radius_km": float, "amount": float, ...}`): `raise`, `lower`, `flood`,
`river`, `fault`, `ore` (+`mineral`), `climate` (+`d_temp`,`sun`,`tilt`,...), `drought`, `quake`, `eruption`, `meteor`,
`plague`, `protect`, `strike`, `inspire`, `move` (+`uid`, `to_cell`), `gift` (+`design` block arrays: leave a machine
in a field for someone to find). Each emits `god_act` and goes in the action log so replays include it.

## Recording format (simulation -> viewer)

A directory. All multi-byte values little-endian. `.bin` files are gzip-compressed bytes.

- `manifest.json`: `{version:1, title, seed, causes:{...}, planet_text, n_face, radius_km:300, step0, steps_per_frame:13,
  n_frames, frames_per_chunk, chunks:[path...], land:[{frame, path, steady:true}...], fields:[{name, lo, hi, log:bool}...],
  site_fields:[...], person_fields:[...], names:{jobs,plan,events,parts,orients,effects,temper,props},
  mats:[{slot, alive_from_frame, text, props[], src[]}...], summary:{pop:[per frame], sites:[per frame], machines:[per frame]},
  events:"events.json", designs:"designs.json", cast:"cast.json", why:"why.json"|null}`
- `land_XXXXX.bin`: Int16 height (m) [C], Uint8 [C] plate, Uint8 [C] river size (0 none, else `0.1 * 1e5^((b-1)/254)` m3/s,
  so a step is 4.6 %), and since the fourth round also Uint8 [C] `down`: which of the cell's neighbours (0..3 in the order of
  `grid.nbr`: +i, -i, +j, -j) takes its water, 255 for the sea and for hollows without an outlet; and Int8 [C] `fine`: 1/256 m to
  add to height, because water finds its way over plains by centimetres and whole metres made some of them level. A file of
  4 C bytes is an old one without the last two; readers must live with both (the simulation in the browser still writes the old).
  - An entry marked `steady` in the manifest: rivers have the size they are over many years (the planet's weather run 20 or more years
    ahead without people when it is made, and again when a god changes the climate), and a new file is written only when
    the ground (a cell by 5 m, all by .5 m on average), a coast, the drainage or the climate changed. So whatever differs between two
    `steady` files was changed by the simulation. Files without the mark hold the rivers of *one year*, which differ by half
    from year to year, and were written every few years for that reason alone: never draw their differences.
  - `down` is what the simulation itself uses. In a hollow that brims over, or on ground heaped up after the rivers were laid, a cell
    can be lower than the one it drains to. Water stands there: its level is `max(height, level[down])`, worked out from the sea upwards.
  - `python -m kindling.history.upgrade old new` gives an old recording (one without god actions) all this from its checkpoints.
- `chunk_XXXXX.bin`: for each frame in the chunk, in order:
  - fields block: Uint8 [F, C]. The first frame of a chunk is raw; later ones are byte differences (mod 256) from the
    previous frame. value = lo + (hi-lo) * b/255, or for log fields exp-spaced: `lo * (hi/lo)^(b/255)`, 0 means zero.
    F = manifest.fields, in order: `temp, snow, ice, moist, forest, farm, dirt, ash, road, people` (people per km2, log),
    `folk` (0..1 ring hue of the majority), `power` (kW of machine power, log), `flowgoods` (t/week passing through, log).
  - Uint16 count, then `count` rows of Float32 [len(site_fields)]: `uid, cell, pop, folk, root_uid, head_uid, fed, warm,
    power, d0, n0, d1, n1, d2, n2, d3, n3, d4, n4, d5, n5` (machine design id and copies), `l0, t0 ... l5, t5` (linked site uid, t/week).
  - Uint16 count, then rows of Float32 [len(person_fields)] for the "cast" (up to 256 notable people per frame, sites'
    heads first): `uid, cell, site_uid, job, health, leader_uid, rank, folk, age_years, fame`.
- `events.json`: `[{id, step, frame, kind, cell, a, b, mag, score 0..1, title, text, uid, design, site_uid, causes:[event ids]}...]` ordered by step.
- `designs.json`: `[{id, name, text, step, site_uid, maker_uid, parent:[..], part[120], orient[120], mat[120], omega[120],
  effect[8][8], temp[8], fuel[8], crew, life, burst, power[8]}...]`. Block index = x*20 + y*4 + z (C order of [6,5,4]).
- `cast.json`: `{uid: {name, born_step, died_step|null, mum, temper[8], text}}` for everyone who appears.
- `why.json`: `{event_id: {text, chain:[event ids], trials, same, without_uid}}` from counterfactual reruns.
- Names of people, sites and peoples are generated from uids by `history.names` (Python) and written into the JSON; the
  viewer never invents names. Site names: `sites.json` `{uid: {name, cell, founded_step, ended_step|null}}`.

A live server serves the same files plus `GET /live` (websocket): server pushes `{"frame": n}` when a frame is
appended; client sends `{"god": action, "at_step": n|null}`, `{"speed": x}`, `{"pause": bool}`, `{"new": {seed, causes}}`,
`{"why": event_id}`, `{"detail": {step, cell, radius_km}}`.

## Viewer (vanilla ES modules, three.js WebGL2, no build step)

`viewer/index.html` loads `viewer/js/main.js`. three.js is vendored at `viewer/vendor/three.module.js`.
`viewer/js/app.js` owns renderer, camera, clock and the layer list. A layer or panel is a module exporting
`create(ctx)` -> `{update(view, dt), dispose(), pick?(ray), resize?()}`.

`ctx = {renderer, scene, camera, data, clock, bus, ui, opts, grid}`; `view = {t (float frame), a, b, mix, height_km
(camera above ground), focus (unit vec), zoom 0..1 (0 planet, 1 workshop), sun (unit vec), px}` where `a`, `b` are the
decoded frames either side of `t` (null while loading; never block, draw what is there).

`data` (viewer/js/data.js): `open(urlOrLive)`, `manifest`, `frame(i)` -> decoded or null and schedules loading,
`land(i)` -> `{height (Int16Array m), z (Float32Array, the same to 1/256 m), plate, river, down (Int32Array of cell indices, -1 nowhere; null
in old recordings), key, index}`, whose `river` is steady for old recordings too, `events`, `designs`, `cast`, `sites`, `why`, `mats`. Decoding happens in a worker. World units: planet radius = 1.
`bus` events: `select {kind:'event'|'site'|'person'|'design'|'cell', id}`, `goto {frame, cell, height_km}`, `play`, `pause`, `speed`, `god`.
Cube-sphere layout must match `core/grid.py` exactly (`viewer/js/grid.js` ports `dirs` and `locate`).

Budgets: 60 fps on a laptop at 1440p, no allocation in `update`, draw calls < 150, everything instanced, uploads
sliced so no frame uploads more than 2 MB. Works at 390 px wide with touch. Look: "Inheritance" by day (relief-shaded
cloth, peoples as pigment soaking along where they live and travel, gold where power is dense), glowing networks at
night. No neon-on-black UI, no emoji icons, no all-caps micro labels, nothing under 13 px, hit targets 44 px on touch.

## First review device: a Pixel 10, through a claude.ai artifact (REQUIRED)

The person will review and debug the draft in Chrome on a Pixel 10, inside a sandboxed artifact frame. This outranks desktop polish.

- Portrait about 410 x 850 CSS px, devicePixelRatio about 2.6, touch only, no hover. Every action must be reachable by
  thumb: one-finger drag turns, pinch zooms, two-finger drag tilts, tap selects. The globe stays visible while panels are open.
  Respect `100dvh`. Page scroll and browser gestures must not fight the canvas (`touch-action:none` on the canvas only).
- Mobile GPU: feature-detect limits, `highp` where precision matters, no float render target without a check for
  `EXT_color_buffer_float`, dynamic resolution, a "phone" quality tier chosen automatically. Handle WebGL context loss.
- Artifact frame: all URLs relative, only the artifact's own files plus cdnjs/jsdelivr/unpkg/Google Fonts. No WebSocket
  or fetch to other hosts, no alert/confirm/prompt, no downloads, no window.open, localStorage only in try/catch. Hash is a
  plain `#name`. At most 256 files, 32 MB each, 64 MB in all; aim for under 25 MB. The first picture must appear before the
  whole recording has loaded, with real progress.
- Built-in debug panel (`viewer/js/ui/debug.js`, opened from the menu, also by `#debug`): frame time graph, draw calls, triangles,
  GPU name and limits, quality tier with manual override, texture/geometry memory, cache and worker state, chunk load
  times, simulation step time, the last 100 errors and warnings (window.onerror, unhandledrejection, console.error, shader logs), layer
  on/off switches, and one "Copy report" button that puts all of it, plus time, place and zoom, on the clipboard as text.
- `tools/build_artifact.py <recording> <out_dir>` assembles index.html + viewer + a recording into a self-contained folder.

### The simulation in the phone's browser

`src/kindling/web/` compiles the real `world.step` for a small `Cfg` to WebAssembly (`viewer/sim/`). It runs in a worker and
produces the same frames, events and tables as the recorder, so the viewer's `data` module treats it as one more live
source (`open('sim:')`): new planet from causes, run, pause, god actions, scrub back. Recorded histories remain the
default first view because they are longer and larger.

### Who owns what, second round

- `world` is written: `create`, `step`, `run`, `founders`. It skips packages whose `init`/`step` do not exist yet.
- `watcher` has its own agent. `viewer/js/ui/debug.js`, `tools/build_artifact.py` and the `sim:` source in `viewer/js/data.js`
  belong to the phone agent; the `ui` agent only leaves a menu entry that loads `ui/debug.js`.

**Settled between the phone and ui agents.** The phone agent's `ui/debug.js` stands (desk panel id `debug`). `data.js` is the only
`sim:` source: panels grow a world here with `bus.emit('open', {url:'sim:', seed, causes})` and go back with
`bus.emit('open', {url:null})`; `main.js` swaps the app, no `location.reload()`. Panels read `data.inBrowser`,
`data.canWhy` and `data.canDetail`. The phone agent makes that change in `ui/home.js` and `ui/setup.js`; the ui agent
owns everything else in `ui/`, and must re-read those two files before touching them again.

## The shared scorecard (it works: ignore any note that the scorecard agent failed)

`tools/scorecard.py` runs whole planets and prints one table; its results for seeds 1-6, tier test, 80 years, each also
with other dice (twins), are in `runs/score/base.json`; tier small, seed 1, 60 years in `runs/score/base-small.json`.
Look at them with `tools/scorecard.py --show FILE`; compare yours with `--compare runs/score/base.json yours.json`.
Run your own through the queue: `tools/heavy.sh nice .venv/bin/python tools/scorecard.py --seeds 1 2 3 4 5 6 --years 80 --out ...`.
It stops after `--minutes` and carries on when run again. The twins show how much of any difference is only chance.

Starting point: 923, 0, 249, 66, 0 and 161 people at the end; half of all towns gone after about 5 years, 14% last 80;
56% of ended towns had joined another town and 28% had moved to a new place; no metal, though furnaces reach 900-1000 C on
four of six planets; almost no raids; deaths of infancy 21%, hunger 21%, illness 14%, accident 10%, cold 9%.

## Shared points in the viewer added later

- `ctx.chore(key, steps)`: work cut into steps and done a little per picture. `warm()` of a layer may return functions, run the same way.
- `ctx.home(site, out)`: where a town really stands (its square), not the middle of its map cell. `ctx.follow`, bus event `follow`.
- `data.busiest`, `Course.scale`: roads, threads and carts are drawn relative to the busiest road of the recording.
- An event's `kind` may be a name or a number. `data.why[id].headline` marks a proven cause; `event.story` names a story's sort.
- `why.json` entries may also have `headline`, `verdict` (needed, held_back, changed, anyway, luck, unclear), `reruns`, `with_same`,
  `with_trials`, `years`, `people`, `with_people`, `tries`. `trials` is 0 when the reruns bear out no claim about the event itself.

## The laws of the picture (fourth round; these overrule every older note on the viewer)

The first real review, on the Pixel 10, found: carts on roads that run under rivers; houses, trees and towns that
change size and drift apart as the camera moves; rivers missing from afar, then present, then somewhere else, close
up; and a camera that jams at the poles. Causes: `course.js larger()` enlarges things (and their distances from the
town's middle) with camera distance; `shaders/globe-bake.js riverLines`, `course.js rivers` and `town.js` each work
out a different river; drawn coasts and heights come from other formulas than those things stand on; roads never ask
where water is; `camera.js` steers relative to north and clamps latitude. None is a detail to patch. The laws:

1. **One place.** Everything on the planet has one position, worked out from the recording and the time shown. The
   camera is never an input: not its distance, direction, quality tier, nor the order in which places were visited.
2. **One size.** Everything is drawn in true metres at every height. `larger()` and every `K` like it go away. People
   about 1.7 m, doors 2 m, cottages 4-6 m tall, a cart 3 m long, broad trees 8-18 m, roads 3-6 m, machine blocks as the
   workshop has them. Heights of the *ground* keep the one constant exaggeration RELIEF. What is too small to see is not enlarged.
   Only **map marks** may be sized in pixels, and must look like ink on a map, never like the object itself: town
   marks, event marks, names, trade threads, and a least width for rivers and roads (a hairline exactly on the true
   centre line, never wider than about 2 px unless the true width is wider).
3. **Detail only refines.** Coming closer adds finer detail within what was visible; nothing larger than about 3 px
   appears, vanishes or moves without a gradual change over at least a 1.5x range of distance. A coast, river, road, town or wood
   seen from orbit is the same one, in the same place, that you land on. A wood seen as colour is the wood whose trees you then see.
4. **One land.** One module (`viewer/js/land/`) owns heights, coasts, river lines and widths, water levels, where each
   town stands, roads, crossings, fields and trees. All layers and shaders read it; none derives its own. What is drawn
   as ground is what things stand on (0.3 m close up). Rivers run downhill in a bed, below their banks, into a sea or lake.
5. **Water is respected.** A road meets water only at a bridge or ford (or ends at a ferry landing), the deck in line with the road and
   clear of the water, its ends on dry banks. Travellers follow the deck. Nothing but boats, bridges, weirs, jetties and mill
   wheels is in water. Solid things do not stand in roads or in each other.
6. **No special place on a sphere.** The camera works the same everywhere, poles included.
7. **Land stays put in time.** Land changes only when the simulation changed it (gods, quakes), and then visibly and gradually.
8. **Old recordings work.** `down` (where each cell drains) is recorded from now on; without it one fallback in the land module derives it.
9. **It must still be fast on a phone**: nothing over about 4 ms of work in a picture, long work in pieces or in a worker.

**Being examined.** So that tests see what is *drawn* rather than what was intended, `ctx.probe` (`viewer/js/probe.js`)
offers: `register(layer, {kinds, items(kind, visit), mask(kind | null)})`. `items` reports every thing now drawn: `{kind, id, dir (unit
vector, doubles), up (m above the drawn ground), size [length, height, width] in m, yaw, alpha, mark (true for a map mark)}`,
computed from the same numbers that go to the GPU. `mask(kind)` draws only that kind, flat white on black, no light, fog, or post
processing, at its real place and opacity. Kinds: sea, river, road, bridge, cart, boat, person, house, works, tree, wood, field, machine,
townmark, trade. It costs nothing when unused. Whoever owns a layer keeps this true.

The exam is `tools/picture_exam.js` + `tests/picture/`. A flaw found by eye becomes a check there *before* it is fixed.
Browsers run through `tools/look.sh` (two slots), whole planets through `tools/heavy.sh` (two slots); the machine has 4 cores.

## The land module (`viewer/js/land/`): law 4

One land, worked out from the recorded heights and `down` alone. No three.js; the same code in the page, in its worker and in Node.
`node tests/viewer_land.mjs <recording>` measures it; `tests/test_viewer_land.py` says what must hold.

**The rule that makes zoom levels agree:** there is one function `height(dir, scale)`. `scale` is the distance in metres between the
points you ask for; detail finer than that fades out, nothing else changes. It runs only on the CPU. The GPU is given its results as
tiles and never has a formula of its own, so what is drawn is what things stand on. A river is likewise one line, and a coarser line is
every 2nd, 4th, 8th.. point of it.

```js
import { LandSource, seats, wayAt, trees, fields, cover, soft, COVER_GLSL, newWater } from './land/index.js';
const source = ctx.land ||= new LandSource(ctx.grid);   // whoever comes first makes it; it has its own worker
source.set(view.land);                                  // every picture if you like: the same ground costs next to nothing
const off = source.on((land, changed) => {});           // each new Land, and at once if there is one. changed: Uint8Array, 1 for every
                                                        // small square (4 x 4 to a cell, face * N * N + j * N + i, N = 4 n) that looks
                                                        // different now, or null for all of it
source.now                                              // the Land, or null for the first second or two: draw nothing invented meanwhile
```
Directions are unit vectors in doubles, heights and lengths metres (not yet times RELIEF), `up` metres above the sea.

**Ground (globe).** `await source.tile(face, level, i, j, n)` -> `{h: Float32Array, rgba, m: n + 3, lo, hi, scale}`: corners of square (i, j) of
2^level x 2^level on a cube face, with a border of one for normals. Neighbours of one level meet exactly; hang skirts between levels.
`null` means the land changed meanwhile: ask again. The whole planet: six tiles of level 0, `n` 128, then 256; close up go down until
`scale` is below 2 m (level 13 with n 32), and to 0.5 m in a town with a brook. rgba: shore (128 is the line), water of rivers and lakes, groves, valley floor.
```js
for (let f = 0; f < 6; f++) source.tile(f, 0, 0, 0, 128, f).then(t => t && upload(f, t));
source.on((land, changed) => { for (const p of patches) if (!changed || source.touched(changed, p)) p.ask(); });   // p: {face, level, i, j}
surface.metres = p => source.now.height(p.x, p.y, p.z);
```
**Water (globe from afar, region close up).** Draw rivers as ribbons, at every height the same line: `await source.ribbons(level, half)` ->
`{dir, data: [level m, half width m, metres to the reach's end, reach].., start, reach}`, all reaches at least `half` metres to each side at
their end. `level` 5 from orbit, 0 on the ground. Greatest
error measured in metres for levels 1 to 5: 26, 94, 257, 257, 260 (99 of 100 reaches: 9, 31, 99, 177, 181); change level while that is under a pixel. The width drawn is
max(true, 1.5 px) with the colour thinned by the same factor; fade reaches by width, never by distance alone. Close up `land.line(reach, 0)`
-> `{n, p, s: [level, half]..}`. The surface is `level`; the bed is in `height`. Lakes: `land.rivers.lakes`, x y z, radius, level of each; their shore is where `water` says so.
```js
const w = land.water(x, y, z, newWater());   // {kind: '' | 'sea' | 'lake' | 'river', bank: m to the water's edge (< 0: in it), half, level, dir: flow, reach, u, height}
```
A river far from the sea is some 3 to 90 m from middle to bank. How *full* it is may follow the recorded `river`; its bed and line may not.

**Where a town stands (labels, marks, trade lines, camera, picking, town plan).** `const S = seats(data.sites)`: Map uid -> number.
`land.seat(S.get(uid))` -> `{dir, up, reach, u, side}`. It never moves while the town lives. Never use the middle of the cell.
The ground is level some 450 m around. `reach, u`: the river beside it, `along(reach, u)` the point of it, `side` 1: the town lies left of the flow. It stands about 40 m from the bank.
```js
label.dir.set(...land.seat(S.get(uid)).dir);
```
**Roads (roads and carts, town streets, trade lines).** `const w = await source.way(S.get(a), S.get(b))` -> null or `{from, to, length, n, dir, up, s, kind (0 land, 1 deck, 2 sea),
crossings, pieces}`. `from` is the smaller number; the way is the same for both directions and for ever: traffic may change its wear, not its line.
```js
wayAt(w, s, at);                             // at = {dir: Float64Array(3), ahead: Float64Array(3), up, kind}: a cart after s metres. It follows the decks by itself
for (const c of w.crossings) bridge(c);      // {kind: 'bridge' | 'ford' | 'ferry', place, dir (across), length, deck (m), level, half, s, id, sea}
for (const p of w.pieces) if (!drawn.has(p.key)) { drawn.add(p.key); ribbon(w, p.s, p.s + p.len); }     // ways share pieces: draw each once
```
A ferry over the `sea` has `to` as well: boats run along its line, carts end at `place`. A road enters its town along the straight last stretch of `way`,
up to the seat: make that a street and let the other streets branch from it. The town's own bridge is on the way already: do not build a second.

**Woods, fields.** `cover(forest, n, soft(scale))` is the share of ground under trees, `forest` 0..1 as recorded, n from the tile's blue channel
((b - 128) / 42); in a shader `COVER_GLSL`. The single trees are `trees(land, dir, metres, (x, y, z) => forest, (x, y, z, id, chance, height) => ..)`:
their mean is that cover. Keep them off roads, houses and tilled fields. `fields(land, seat, {ways})` -> strips `{dir, along, length, width, up, id}`, nearest first:
draw the first so many as are tilled. Call it once per town, not per picture (some 50 ms).

**Costs** (one core, a desktop): a Land 1 to 2 s, in the worker; `height` 2 to 6 us, `water` 5; a tile of 128 about 50 ms; a road some 20 ms, a very long one 2 s.
Not in a frame: more than about 300 `water` calls. A god's edit is there again after about one build.

`viewer/js/probe.js`: `ctx.probe ||= new Probe()`, see its head. To be deleted once unused: `course.js`, `layers/ground.js`, `shaders/globe-bake.js`'s
heights and rivers, `metresAt` in `shaders/region.js`, `eased` in `shaders/globe-surface.js`, the river in `town.js`.
