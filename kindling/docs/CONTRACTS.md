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
up; and a camera that jams at the poles. Causes, all gone now: `course.js larger()` enlarged things (and their distances from the
town's middle) with camera distance; `shaders/globe-bake.js riverLines`, `course.js rivers` and `town.js` each worked
out a different river; drawn coasts and heights came from other formulas than those things stood on; roads never asked
where water was; `camera.js` steered relative to north and clamped latitude. The laws that keep them away:

1. **One place.** Everything on the planet has one position, worked out from the recording and the time shown. The
   camera is never an input: not its distance, direction, quality tier, nor the order in which places were visited.
2. **One size.** Everything is drawn in true metres at every height. Nothing may grow with the camera's distance. People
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
5. **Water is respected.** A road meets water only at a bridge (or ends at a ferry landing), the deck in line with the road and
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

The exam is `tools/picture_exam.js` + `tests/picture/`. Crowded planets want `--books <folder>` with `<recording>.bin` made NOW by `tools/bake_roads.mjs --out`, or it waits a minute for roads and says "never settled". A flaw found by eye becomes a check there *before* it is fixed.
Browsers run through `tools/look.sh` (two slots), whole planets through `tools/heavy.sh` (two slots); the machine has 4 cores.

A flaw found by eye gets a check in a file of its own, which the exam picks up by itself: `tests/picture/flaws-<whose>.js` for pictures (see `flaws-ui.js`), or a plain
Node script `tests/picture/<whose>.mjs` that ends with a code other than 0 when something is wrong. `X.holes` takes the sky away first; before, it could not see any hole.

**Measures** (`ui/measures.js`, legend in `ui/view.js`). Goods are lines along the ways, power a disc on each town, in the five colours and widths of the legend, on a scale that ends just above
the most in the recording. The ground under them only turns pale and has no colours of its own for them. Seen from near by the disc of a town parts into pins, one on each machine with its kW,
and the discs of towns shrink to them; the legend's last line says what the place in the middle has. Under Water rivers are the strongest thing on the map and the sea is flat and dark. The colours of temperature are in `shaders/heat.js`, once, for the globe and the legend.

**Names** (`ui/marks.js`). `ui/place.js` finds each name a place beside its spot, the greatest town first; where none of twelve is free it stands off with a thin line. *Names keep still* (`arrange` in `place.js`, which Node can test): every picture they go along with their spots, and six times a second it is asked whether they may stay.
One that is there stays while it touches nothing; a new one needs 5 px to spare from names and 12 from panels and the edge, and must still have its room 1.2 s ahead as the map moves now. Who changes sides fades out there and comes up here. While the map moves only the five greatest may push
a smaller one away, and they stay as long as their spot is well in sight, if need be up to 20 px over the edge or 10 under a panel. Nobody changes sides more than twice, nor the size of its letters more than once in 6 s; who else lost its room comes back after 3 s, to its own spot alone; when all has lain still for half a second it is set right by people alone, so that the same view shows nearly the same names however one came. The words of signs go by the same rules. Whatever is written on the map goes through `arrange`. `ui/realms.js` works out whose colour lies where on the screen, by the globe's own rule
(`DyeBake` in `shaders/globe-bake.js`; change both together; the swing of the lines and the wandering of the borders are read from the same noise), so that a people's name lies on its own land or on nobody's. `ui/coarse.js` reads shores and heights roughly for it and for `ui/globelet.js`, the little globe on the card while time is pulled.

**Woods from on high.** From some 8 km up to 60 the edges of woods run out softly and open ground among them takes on their green, by the recorded share of forest: dark woods with pale hard-edged clearings looked like camouflage and hid the mountains (`flaws-rejoin-4.js`). There is as much wood in all as there are trees; only its edges are spread. A fine grain, 2 to 3 points of the picture wide at every height, keeps the country from looking like a carpet; anything wider shows as blots.

## The land module (`viewer/js/land/`): law 4

One land, worked out from the recorded heights and `down` alone. No three.js; the same code in the page, in its workers and in Node.
Tests: `tests/test_viewer_land.py` says what must hold, `tests/viewer_land.mjs` and `tests/viewer_land_flaws.mjs` measure it.
`tests/picture/land.mjs` asks what eyes found wrong with the picture; the exam and `tests/test_picture_land.py` run it, and so for `tests/picture/land-lines.mjs`, which asks whether the lines of the land look grown: rivers off the map's grid,
springs that begin small, one shore to a lake, roads a cart could climb. Where the hills lie between the rivers: `relief.js`. Where the rivers lie between the cells: `net.js`. It keeps which basin drains to which mouth, as recorded, but lets the streams inside a basin
find their own way: `down` knows four directions, and great rivers ran in square corners. A recorded great river stays near its recorded valley. `tests/picture/land-grown.mjs` watches over that, and over mouths.
Water that comes to the drawn shore ends there; it does not run on along the beach. The hills know the rivers: `carve` in `relief.js` cuts each valley into them, and brooks begin on the open slope. `tests/picture/land-rivers.mjs` counts hairpins, sticks, corners, spokes and rivers side by side,
`land-carved.mjs` springs in a pit, `land-bridges.mjs` bridges too long or too low and hard corners of roads beside towns; `VIEWER=<folder>` asks other code the same. An edit of the heights may now move rivers and places up to ten cells away (it was seven), because courses are eased over nine.
**Rivers keep apart** (`gather`, `spread` and `mend` in `rivers.js`), after the courses are laid and before anything else is worked out from them. A side stream that comes within 780 m of a greater one on its way to the same river, or of that river, turns into it there
and ends (`next`, `join` say where; its water is in the greater one from there on); so `next[r]` need not be the reach of the cell that `down` names. Whatever does not meet is pushed to 780 m from each other where it can be. Where two still cross because one goes to a mouth beyond the other, the lesser ends in the greater (`lead`). All that looks at straight steps between points; last of all `mend` looks at the curves that are drawn through them, wherever two come near, and repairs what still crosses there (a spur at a node is cut off, a brook begins below the place, or it ends there). And no river turns back beside itself: where a course sways aside by more than the radius of its turn, as it can at the node of a short reach, the line beside it ran backwards for a while, a spike that looked like two streams ending in a stump.
Where the curve turns by more than 107 degrees within 45 m to either side (more for a wide river) that loop is cut off, or points that lie in a heap are set evenly (`sharpAt`, `worst` in `mend`); a try that crosses anything or goes further out to sea is taken back. A pair nothing helps is left as it is and must never stop the rule elsewhere. Never make two such streams run straight instead: they were ruled sticks.

**Mouths open into the sea** (`firths` and `firth` in `land.js`). A course that simply ran to the shore had banks cut off with a ruler and square corners. So round every mouth `look` bends `coast` itself: distance to the shore and distance to the river's edge are joined by a smooth least,
which leaves the one line and comes to the other without a corner at any angle, 3.4 to 6.4 half widths far, differently on the two sides. It is worked out from the course at its finest whatever `scale` is asked, so it lies in one place from every height; courses, widths and places for towns stay as they were. `brink`: where the course had its water
still above the sea at the drawn shore (`along`, out[6]), it now comes down to 0 there. In the picture the river thins out over the sea between the opening banks (`thin` in `WATER_FRAG`). `land-grown.mjs --only banks` counts ruled corners at mouths, and so does the exam ("mouths where they are"). `look(.., SHORE)` asks for `coast` alone, without any river's bed.

**The book of roads** (`land/book.js`, written by `tools/bake_roads.mjs`, which `tools/build_artifact.py` calls; `roads` in the manifest). To find the roads of a crowded planet takes a phone many minutes; a recorded history has the same
ones every time, so they are found once, when the page is put together: 1 to 2 MB. `Roads` looks into the book first and seeks only what is not in it. Its lands are known by what they are made of, and some heights are compared: a book
of another land or of an older program is not used, with a warning: whoever makes `roads.js` find other lines raises `BOOK` in `land/book.js`. **The land must be the same to the last digit in every engine**, or no book fits: whatever shapes the land, its rivers, roads, woods and towns takes its sines, logarithms and odd powers from `exact.js`, never from `Math` (`tests/viewer_exact.mjs`; the exam compares the land of a browser with that of Node). Until the book was numbered 4 every one was refused on phones. Recordings in `runs/` have none, so tests and the exam always see what the code does now. `node tests/viewer_book.mjs <packed recording> <roads.bin>` compares both ways.

**The rule that makes zoom levels agree:** there is one function `height(dir, scale)`. `scale` is the distance in metres between the
points you ask for; detail finer than that fades out, nothing else changes. It runs only on the CPU. The GPU is given its results as
squares and never has a formula of its own, so what is drawn is what things stand on. A river is one line; a coarser line is
every 2nd, 4th, 8th.. point of it.

**Units.** Directions are unit vectors in doubles (Float32 is 2 cm to 4 cm out: subtract the camera or the middle of the square before you hand
them to the GPU). Heights and lengths are metres. `up` is metres above the sea, not yet times `RELIEF`: draw at `groundRadius(up)`.

### The source
```js
import { LandSource, seats, wayAt, cover, soft, COVER_GLSL, newWater } from './land/index.js';
const source = ctx.land;                                // the app makes the one source, tells it `view.land` in every picture and closes it: layers only read.
                                                        // It has 2 workers, 3 where there are 6 cores. In a test without the app: new LandSource(grid), and call `set` yourself
source.early.then(six => {});                           // the whole planet, 6 squares of level 0 with n 128, before the first Land: no rivers yet.
                                                        // null if the Land was there first
const off = source.on((land, changed) => {});           // each new Land, and at once if there is one
source.now                                              // the Land shown, or null at first: draw nothing invented meanwhile
source.settled                                          // is it the one `set` was last told of?
source.high                                             // [m, m]: above the first lie 35 of 100 places on land, above the second 3. For colours of heights: every planet has its own. Unset before the first land
```
`changed` is null (everything), or a Uint8Array with 1 for every small square that looks different now: 4 x 4 to a cell, index
`(face * N + j) * N + i`, N = 4 n. Do not read it yourself: `source.touched(changed, {face, level, i, j})`.

**Promises.** `tile`, `trees`, `way`, `fields` give promises. They are worked out off the page, the least `urgency` first.
- Ask for the same thing as often as you like: it is remembered, and asking with another `urgency` moves it in the queue.
- A promise survives a change of the land: what it gives belongs to `source.now` at that time. You need not ask again because it was late.
- `null` means: there is none (no road there), or somebody called `source.forget(promise)`, or the source was closed. Never "try again".
- `source.forget(promise)` for what went out of view before it came. What has come already stays remembered: 64 MB, the longest unused goes first.
- After `on(f)` with something changed: ask again for what `touched` says, and *keep showing the old one until the new one is there*. The same for roads.

A god's edits may come faster than lands are built. The source finishes the one it is at, shows it, and goes on with the newest; squares of
the land shown go on coming meanwhile.

### Ground: the globe, and the region close up
`source.tile(face, level, i, j, n = 32, urgency = level)`: the square (i, j) of 2^level x 2^level on a cube face ->
`{face, level, i, j, n, m, scale, lo, hi, h, coast, rgba, rivers}`. `h` (Float32, metres), `coast` (Float32, 0 on the shore, below 0 at sea, about 1 half a cell inland: cut shores by this, by height they get saw teeth) and `rgba` have m x m points, m = n + 3: the (n+1) x (n+1) corners and one row
more all round, for normals. Corner (u, v) is at `(v + 1) * m + u + 1`; its direction is `dirs(face, -1 + (i + u / n) * 2 / 2 ** level, -1 + (j + v / n) * 2 / 2 ** level)`.
Neighbours of one level meet exactly; hang skirts between levels. **Split each small square from (u+1, v) to (u, v+1)**, as three's PlaneGeometry does:
rivers are laid on just those triangles. rgba: r the shore (128 is the line, 255 half a cell inland), g water, b groves, a valley floor (0 hills, 255 meadow by the water).
```js
source.early.then(t => t?.forEach((q, f) => show(f, q)));                              // something true to look at in the first second
const p = { face, level, i, j, ask() { this.wait = source.tile(face, level, i, j, 32, distance).then(q => q && show(this, q)); } };
source.on((land, changed) => { for (const p of patches) if (source.touched(changed, p)) p.ask(); });       // the old square stays until show()
leaving(p) && source.forget(p.wait);
surface.metres = p => source.now ? source.now.height(p.x, p.y, p.z) : 0;               // what everything stands on, close up
```
Go down until `scale` (spacing of the points: 3680 m for level 0 with n 128, 115 m for level 7 with n 32, halved by each level) is below 2 m, level 13; to 0.5 m in a town with a brook.
Seen from afar valleys fade out between 250 and 800 m of spacing. So a thing stands on *the square that is drawn*, not on `height`, while the drawn square is
coarser than some 30 m: take its height from `h`, or do not draw things that small.

### Water: rivers with every square, the region close up
`tile.rivers` is `{start, reach, dir, data}`: line k has points `start[k]` to `start[k+1] - 1`, on reach `reach[k]`; `dir` x y z; `data` four numbers for each point:
`up` (m), half width (m), level of the water (m), u along the reach (0..24). The lines are cut off at the edge of the square, exactly where the neighbour's begin. **`up` is never below the
drawn triangles** at any level, so a ribbon at `up` cannot sink into the ground. There are no rivers to ask for elsewhere and nothing for the whole planet at once.
```js
function ribbon(q, k) {                                  // q: a square, drawn and replaced together with its ground
  for (let p = q.rivers.start[k]; p < q.rivers.start[k + 1]; p++) {
    const half = q.rivers.data[p * 4 + 1], seen = Math.max(half, .75 * metresPerPixel), strength = Math.pow(half / seen, .5);
    vertexPair(q.rivers.dir, p, seen, q.rivers.data[p * 4], strength);                 // up + a hair (polygonOffset), for the slope across it
  }
}
```
From afar a river is thinner than a pixel: draw 1.5 pixels and take some of the colour away, as above. Fade by width, never by distance alone.
```js
const w = land.water(x, y, z, newWater());   // {kind: '' | 'sea' | 'lake' | 'river', bank, half, level, dir: flow, reach, u, height}
```
`bank` is metres to the water's edge, below 0 in the water. Up to 45 m it is exact; beyond, the water is *at least* that far. `reach` is -1 where no river is near. Rivers are 3 to 90 m
from middle to bank, half of them under 5, and great ones open to about twice that at the sea; none falls more than 25 in 100. Lakes: `land.rivers.lakes`, x y z, radius, level of each; their shore is where `water` says so, or `shoreOf` in `rivers.js`, whose `scale` leaves out bays too small to see.
How *full* a river is may follow the recorded `river`; its bed and line may not.

### Where a town stands: labels, marks, trade lines, camera, picking, town plan
```js
const S = seats(data.sites);                             // Map: uid -> number of its place. For the whole recording, once
const s = land.seat(S.get(uid));                         // {dir, up, reach, u, side, drowned}, or null if there is no such number
if (s) label.dir.set(...s.dir);  if (s && !s.drowned) town.build(s);
```
A town never moves while the land stays. A god's edit moves those in the cells round it; farther off only some down the same river, which now carries more or less water, mostly by some metres
(measured on the hardest edit there is, a 900 m mountain that turns a river: 1 place in 200 beyond four cells, the farthest by 2.4 km, where a river's course itself changed). So ask `seat` again after `on`. Never use the middle of the cell.
`drowned`: in this land the cell is under water or has no dry spot. Then `dir` is the middle of the cell and `up` the water: a name can be written there, but build nothing.
By a river the place is 40 m from the bank; `reach, u` is the river beside it, `land.along(reach, u)` the point of it, `side` 1: the town lies left of the flow.
A cell's second and third place may have no river (`reach` -1) where its brook is steep or narrow: there they stand on a level terrace.
Such a terrace never fills the valley of a river that goes by (`terrace` and the end of `look` in `land.js`): it did, for every second one within 600 m of a river, and the river ran in a gorge as wide as its water, up to 60 m deep, with a road climbing 24 m within 7. It now lies as low as the slope stands 150 m towards the river, and the valley keeps its own walls.
**How level it is:** within 200 m in every direction (3 m more or less). At 300 m in 3 of 4 directions or more; at 450 m in some 7 of 10, where the others have risen by 20 m, in
one town of ten by 60 to 80 m: that is the wall of its valley, and the valley runs along the river. So let a plan follow the river, and ask `water(..).height` before a house is put further out than 200 m.

### Roads: roads and carts, town streets, trade lines
`await source.way(S.get(a), S.get(b), urgency)` -> null or `{from, to, length, n, dir, up, s, kind (0 land, 1 deck, 2 sea), crossings, pieces}`. `from` is the smaller number. The way is the same in both
directions, whatever was asked before, and for as long as the land there stays: traffic may change its wear, not its line.
```js
wayAt(w, s, at);                             // at = {dir: Float64Array(3), ahead: Float64Array(3), up, kind}: a cart after s metres. It follows the decks by itself; going back: w.length - s, and turn `ahead`
for (const c of w.crossings) bridge(c);      // {kind: 'bridge' | 'ferry', place, dir (across), length, deck (m), level, half, s, id, sea}: build each id once
for (const p of w.pieces) if (!drawn.has(p.key)) drawn.set(p.key, ribbon(w, p.s, p.s + p.len));            // ways share pieces: draw each once
```
A piece's `key` changes when its line or height changes, and only then: after a new land keep what still has its key and throw the rest away. Lay the ribbon through the way's own points (`dir`, `up`):
they are as close as the ground needs, within half a metre of it. Give the ribbon's edges their own `height` where it is wider than some 6 m. Roads are for close up; from afar draw them with a hair of offset.
A ferry over the `sea` has `to` as well: boats run along its line, carts end at `place`. The town's own bridge is on the way already: do not build a second. A road ends at the seat: make its last stretch the
main street and let the others branch from it. Ask for the ways in view only, the busiest first; one takes 20 ms to some seconds the first time, and the next one along the same road next to nothing.

### Woods and fields
The share of ground under trees is `cover(forest, n, soft(scale))`: `n = (b - 128) / 42` from the square's blue channel, `forest` 0..1 as recorded, **between cells `grid.sample(array, x, y, z)`**, which is the
same as `faceUV` with a linear filter in `GRID_GLSL`. In a shader: `COVER_GLSL`, `woodCover(forest, n, soft)`. The single trees are those very woods:
```js
const t = await source.trees(face, 9, i, j);             // level 9: squares some 900 m wide. {n, dir, up, least, size: 0..1, id}: every place where a tree can stand, on dry ground
for (let k = 0; k < t.n * share; k++)                    // the list is in the order of leaving out: its first tenth is the same wood, thinner. share 1 close up, less farther out
  if (grid.sample(forest, t.dir[k*3], t.dir[k*3+1], t.dir[k*3+2]) > t.least[k] && !onRoadOrField(k)) tree(k);
```
When only `forest` changes (every month), compare again: nothing has to be asked for. Keep them off roads, houses and tilled fields yourself.
```js
const f = await source.fields(S.get(uid), [S.get(a), S.get(b)]);       // clear of its roads to a and b. Strips {dir, along, length, width, up, id}, the nearest first; [] for a drowned town
for (const strip of f.slice(0, tilled)) draw(strip);
```

### A god's edit
```js
const edited = { height, z, down: null, key: 'my edit ' + ++n };       // as data.land(i) gives it; without `down` the rivers find their own way
source.set(edited);                                                    // the change is there after about one build; `changed` names the squares; elsewhere nothing moves
```

### What it costs
One core of a desktop with nothing else to do; a phone takes 3 to 5 times as long. The early squares 0.5 s, a Land about 1 s, both in the worker. `height` 2 to 6 us, `water` 5 to 8, `seat` one `height`.
A square of level 0 with n 128 about 30 ms, others 3 to 5 with n 32, the trees of a square 30, the fields of a town 50. Not in a frame: more than about 300 calls of `water`. A Land is 23 MB, once in the page and once in each worker.

`viewer/js/probe.js`: `ctx.probe ||= new Probe()`, see its head.

## The one viewer (`viewer/js/app.js`): what holds the parts together

- `ctx.land`, `ctx.surface` (`metres(dir)`: the height or the lake's level there, below 0 in the sea) and `ctx.home(uid, out)` (where a town stands) belong to the app and are there before any layer.
- **When a layer fails** the others go on. Without the globe (its shaders refused, or `?without=globe`) `fallback.js` draws the same land from the same squares, simply: `show(true, true)` means for good, then it refines
  up to level 12 as you come near, with rivers as ribbons, so that towns, roads and people still stand on it. Until the globe is ready it shows the planet in six coarse squares.
- **Fading things in and out** (`shaders/fade.js`): `thinned(share)` in the shader and `soften(renderer, material)` on the material. A thing that stands is thinned over the samples of a pixel where the screen has several,
  and in a fine pattern where it has one. Standing things never use blending: they would need sorting.
- **The hour**: an hour that is held is tied to the place looked at when it is chosen, after a jump and at the end of a flight, never while the camera moves: carrying the sun along flipped day and night at the poles.
- `opts.trade === false` hides trade threads and travellers; roads stay, because they are part of the land.
- The compass (`ui/compass.js`) is a panel like the others; a tap turns north up.

## Who gives what, fifth round (each of globe, town, region, flows, near writes one paragraph; read the others')

**flows** (`layers/flows.js`, `shaders/flows.js`, `ui/marks.js`). I draw, and answer the probe for: `road` (every road between two towns, from seat
to seat, on over every bridge, at every height from orbit to the ground: its true width, never under 1.5 px, in the colour of trodden earth), `cart`, `boat` (under way
between places; boats lying at a jetty are the town's), `trade`, `townmark`; also lamps seen from afar, event marks, lines of authority and the names of towns.
- *You get* `ctx.roads` as soon as my layer is there (null before, and null again if it is switched off): the one list of the roads that exist now.
  ```js
  ctx.roads.version                          // grows when a road came, went or changed
  ctx.roads.each(r => {})                    // {way, from: uid, to: uid, key, use: 0..1 (how trodden), show: 0..1 (fades in and out)}: way as source.way gives it
  ctx.roads.of(uid)                          // those of one town, [{way, back: true where the town is at the way's far end, to: uid, use, show}], the busiest first
  ctx.roads.crossings                        // Map id -> crossing (bridge | ferry, as in way.crossings) with .use and .show added: build each once
  ctx.roads.half(use)                        // half the width of the road in metres, 2.1 .. 3
  ```
  Whoever wants roads takes them from here and asks `source.way` for no others, or there will be roads that nobody uses.
- *Which roads there are* is a matter of the moment shown alone: `ways.js` reads what went between towns in every recorded moment of the twelve years before it (chunks that
  are not in memory are fetched when nothing else is loading), so none appears or vanishes from one moment to the next. Carts stand where `view.time` puts them, at 1.4 m/s, and never by the height of the eye.
- *Nobody wades.* Every way meets a river on a bridge from bank to bank, 1.2 m above the water and more and some 5 m longer than the water is wide, and `up` of its points is the deck: the land has no fords. Within 350 m the bridge shows its own deck;
  from 650 m on my road runs over it as well, so that there is a road over the water at every distance.
- *What is much trade* is the same on every planet and in every year: 6 kg a week (`LOAD` in `ways.js`) make an ordinary road. Never measure against the most in a recording: in a history that is still growing, past years changed.
- *A road ends at the boards* of a landing stage: `line.gaps` in `ways.js` says from where to where, as `spec` and `landings` in layers/region.js build them. When the land is made anew, what goes on a road stays if its line is the same.
- *Two roads side by side* (nearer than some 9 m) are drawn as one broad road until they fork; the lines themselves stay the land's.
- *One line for all who go the same way* (`land/roads.js`): the way between two places of the net is found and worn smooth once (`arm`), a road that would creep along within 60 m of one that comes before it goes on that one until
  they part (`stem`, `before`: decided by the net alone, never by who walks there; a town's ways to its landing places too), and only near a corner is the line bent for those who turn there. Where two pieces meet at an angle both are drawn round
  over the joint (`meet`; remembered as pieces are, in the book too). All who land within 350 m of each other land at one place (`landing`). `tests/picture/roads-lines.mjs` counts sharp corners and twins.
- *By night a road is ground* and has the ground's light: starlight and the pools round the towns, read from the globe's own uniforms (`uTown`, `uTownR`, `uTowns`, `uNightGlow`), not `light()`.
- *A town not told of yet* (on a living planet its frame comes before `sites.json`) has no seat, and is not drawn until it has one: never in the middle of its cell.
- *Goods on the map* are pale dashes moving along the line, never dots; every sign of an event is small (in pixels) and has its word beside it (`ctx.flows.signs`, `ui/marks.js`).
- *I need* from **region**: the bridges, with their ramps, and the ferry landings, from `ctx.roads.crossings` (settled with region; so neither town nor I draw them); no country roads of its own; its
  streets begin at my roads, its square may lie over their ends. I go on importing `LIGHT_GLSL`, `BUILD_FRAG` (shaders/region.js) and `shape('cart' | 'boat')` (props.js): please keep these names
  and their attributes, or tell me here. From **town**: the plan keeps houses off `ctx.roads.of(uid)` (the way's last stretch is the main street). From
  **globe**: no painted roads or trade threads any more, and `ctx.surface.metres` = the height that is drawn. From **near**: people who walk between towns stay to the sides, 1 m and more off the
  middle; carts keep to the right hand, 1.3 m off the middle.
- *Handing over a town.* `townmark` is a flat round spot of ink, 5 to 13 px across by people. It is at full strength while the town (some 300 m) is smaller than about 14 px, and gone when it is 34 px
  across: with a phone's lens from some 40 km down to 16 km. So the town's tint, squares and roofs must already be there, as faint as their size makes them, at 40 km.
  After dark the same spot is the town's lamps: a point from afar, then a pool of light as wide as the town, gone (between 70 and 300 px of radius) when its windows are seen one by one.
- *Signs of events* are lines of ink, never blots; those of water, drought and frost stand upright over the place, 30 px across at every height, on a rim of paper; and chalk by night, always as small, one at each place (the others are words); those of towns fade between 11 and 4 km, before houses are seen.
- `ctx.flows.towns` tells where every town is on the screen; `face` there is how steeply one looks down on it (0 edge-on, 1 from above). Below about .1 there is no spot and no name.
- Draw order: roads 1.5, carts 3, trade and marks above 6. Country roads lie a hair nearer to the eye than the ground (0.1 m + 0.2 % of the distance, more from orbit).

**globe** (`layers/globe.js`, `layers/squares.js`, `layers/sky.js`, `shaders/globe-*.js`, `textures.js`). I draw *all ground and all water, at every height* from orbit to your feet, and answer the probe for `sea` (lakes too), `river` and `wood` (the colour of woods; the trees are region's).
The ground is the land module's own squares (`source.tile`, n 32), nothing else; rivers are the lines that come with those squares: true width, never under about 1.5 px, with moving water, beds and wet banks close up.
From its spring a river's ink grows over 40 pixels, never over a stretch of land: a town near a spring has its river at every height. From afar a river is ink on the map, as strong as its rank: the greatest show from orbit, a river with a town on it counts as a wide one from there down to the sea, the others come in one after the other as there is room.
Clouds are thinner over land than over sea by a soft map (`CoverBake`), never by the shore itself, and lie over the peaks.
Nobody else draws ground, sea, lakes, rivers, banks or shores, or cuts a hole in mine (`ctx.globe.cut` and `ctx.globe.land` go away, and so does the ground patch and river of region).
- *You get* (as soon as my layer is there):
  ```js
  ctx.surface.metres(dir)                    // = source.now.height(dir): the finest ground, below 0 in the sea. The camera, picking and things that stand use this
  ctx.globe.up(x, y, z)                      // metres of the ground *as it is drawn now* there (surface of the water over sea and lakes): some 1 us, no allocation. NaN before the first square
  ctx.globe.version                          // grows when squares came or went: ask `up` again for what you show far off
  import { LIGHT_GLSL } from '../shaders/globe-common.js'   // from shaders/region.js, moved here: lampDir, dayAt, light(col, N, d, ao), haze(...): the light on the ground, so that everything stands in the same one
  ```
- Squares are about as fine as 3 px. Within 1 km that is centimetres off `height`; from 10 km up it may be some metres: there use `up`, or lay things on the ground with the ground cloth.
- Draw order: ground 0 (writes depth), rivers 1 (see-through, they write no depth: piers and posts show through), then flows' roads 1.5 and the rest. Nothing of mine is pulled towards the eye by more than .1 m + .1 % of the distance.
- *What lies on the ground* is read at a true size and never by the height of the eye. Grass, scrub, waves and closed woods are two small pictures that repeat (`bakeFine`), laid turned over each other; woods are a plain cloth above some 9 m a pixel (nothing between a tree and a wood is lit like a crown); from 5.6 down to 0.9 m
  a pixel the globe draws the very trees of `land/wood.js` from above (`crowns`), so the region finds them where they were. `winter(d)` gives snow, sea ice, mean height and warmth smoothed over some ten kilometres: snow goes by it and by height
  and slope, not by the cell. The colours of the peoples begin at the towns' true seats; where two peoples meet each point has the dye of the stronger claim, never a mixture of two hues, which is the hue of a third; they are ink on the map (a line, a thin wash along it), laid on after the light and gone below some 15 km. Near a shore slopes are told by the land alone.
- *Who has the byte of the snow already* takes its amount by `snowLog(data)` (globe-common.js) and lays it on with smoothstep(.10, .32): machines, trees, roofs. No other thresholds anywhere. Roads, carts and boats below 90 km ask `whiteAt(d, height)` (`WHITE` in shaders/region.js), as trees do: the byte of the cell alone made a road white over bare ground.
- *Light of a town on the ground by night*: `uTown, uTownR, uTowns, uNightGlow` are in `shared(ctx).uniforms`, filled by the globe, and `groundLight(col, d, rel, snow, px)` in `GROUND_LIGHT_GLSL` lights anything that lies on the ground as the globe lights the ground: roads and the roads over bridges. Do not write a second formula. A camp's pool is almost gone when its windows are seen.
- *Snow* has one rule, for ground, roofs, trees, roads and clothes: `snowOn(rawByte)` in `SNOW_GLSL` (after `REMAP_GLSL`, with `uMapS`, `uMapO` of `shared(ctx).uniforms`), or `snowOf(data)(rawByte)` in a script, both in
  `shaders/globe-common.js`: 0..1 white, a dusting at 3 kg/m2, all white from some 12 on. Do not compare the byte itself: its scale differs between recordings.
- *From region*: `painted(rel)` as you wrote it; I lay it over my colour, on land only, after snow and dye. I do not paint fields or roads: under a tilled field you see your strip, from far off the tint of the cloth.
  Woods as colour are mine at every height with `woodCover`, exactly the groves in which `source.trees` stand.
- *One law of air*: `airBefore(dist, ndv, thick)` in `AIR_GLSL` (globe-common.js) for the ground and for all that stands on it; `haze(col, rel, d, k)` asks it and no longer minds `k`. A tree 150 m off is clear, flat country 60 km off lies in haze, land seen from above keeps its colour.
- *A river ends at the shore that is drawn*, not at a line of its own: its last kilometres take the depth, colour and waves of the sea (`seaBase`, `tides`) and thin out like smoke. Inland, ground below the level of the sea is the bed of a river and never sea (`shoreline`). The bands of a river face the way it runs over the same metres in every square (`onward`), or they fold over each other.
- *Borders* are a band of colour with dashes and dots, a river is a whole blue line: keep the two apart. Closed woods from high are the groves of `land/wood.js` point for point (`groveTable`), with the noise of `land/noise.js`: change both or neither.
- *Squares* hang skirts as deep as the ground beside them needs (`hem`); when the eye comes down all levels below it are sent for at once (`squares.scout`). The nine nearest towns light the ground, and a lamp fades in and out before its place is given to another.
- The peoples' dye is a soft stain where they live, darker at the seats of towns. No threads, roads or gold cords are painted by me any more; lamps at night by me only as a glow of the ground, single lights are region's and flows'.

- *Whose people a town is*: `S.folk` of a town in `frame.sites` is its dye (dyes.js gives neighbours unlike ones), `frame.sites.kin[row]` the hue that was recorded: skin and features go by `kin`, clothes and maps by `folk`. A packed `manifest.json` may carry `dyes`, so that the map is right before the history is read.
- *A planet grown in the browser outlives its picture*: when the graphics chip drops the page, `data.keepSim()` hands the running worker on and `open('sim:', { kept })` goes on with it (tests/picture/flaws-rejoin-3.js). A living planet's 'data' is told only when a file says something new.
- *Trees at the eye* fade between 17 and 9 m from it, or one crown is the whole picture. What a machine paints on the ground is wiped when its town is left.

## Region: towns, woods, fields, and the ground cloth (`layers/region.js`, `shaders/region.js`, `props.js`, `paint.js`)

I draw, and answer the probe for: `house`, `works`, `tree`, `field`, `bridge` (from `ctx.roads.crossings`, with ramps; ferry landings too), and `road` for the streets inside towns. Everything has its true size at every
height; nothing grows with the camera. The colour of woods from afar is the globe's (`woodCover`).
- **The ground cloth.** What lies *flat on the ground* (fields, streets, yards, pits, soft shadows, crowns and roofs seen from afar, the worn ground of a town) is painted into three square textures around the point looked at,
  each some times wider than the one before, and the globe's own shader lays them over its colour. So it lies exactly on whatever ground is drawn, cannot sink or poke out, and grows finer or coarser without a seam.
  ```js
  import { paintOf } from '../paint.js';  const paint = paintOf(ctx);          // whoever comes first makes it. Uniforms: { ...paint.uniforms }, shader text: paint.GLSL (WebGL2, fragment shader)
  ```
  ```glsl
  vec4 p = painted(rel);            // rel: this spot relative to the eye, in planet radii. p.rgb colour with its strength multiplied in, p.a strength: 0 where nothing is painted
  col = col * (1. - p.a) + p.rgb;   // after snow and dye, before the light: the snow on fields and roofs is in it already
  ```
  `uPaintOnly` is 1 while the probe shows one kind that is painted (`paint.shows(kind)`): then the ground is drawn as white times `p.a`. At most one of the three is painted anew in a picture, and one of more than 40 drawing calls over several pictures, on a spare canvas that takes its place when finished; which spot lies where is worked out
  from two floats a number, exact to millimetres. A painter in it uses `CLOTH_GLSL` (`onCloth`) and `paint.brush`.
- **What is seen from where.** Which trees, houses and bridges there are never depends on the quality, only how they are drawn: houses stand up to 3.6 km from the eye (farther on better phones) and dissolve into their painted
  roofs from 2.3 km; trees are solid up to some 230 m from the eye (900 m on the best; young ones up to .7 of that), then *cards*: one triangle a tree that faces the eye (`CARD_VERT`) and shows a picture of the solid one. `cards.js` draws those pictures
  once at the start, from the very shapes of `props.js`, from 16 sides and 7 heights; they hold how the surface lies and how high up it is, not colour, so `treeLight` puts light, snow and season on both alike. Change a tree in `props.js` and its far form follows; never draw a second tree in a shader. The cards come straight from the rows of
  its square, up to 3 to 4.2 km (young ones 1.2 to 1.7); then painted crowns until those are some two pixels wide, 2.2 to 7.5 km (`seenTo` in `shaders/region.js`; each fades over twice its distance, young ones too at distances of their own). What stands low by the water (works, weirs, trees) is drawn nearer to the eye by depth alone (`clearOfBank`), since the coarse ground far off covers the bed of a stream. Each tree changes at a distance of its own, never by how steeply one looks. After that the ground's own colour of woods goes on alone. Bridges go between 4.8 and 7.5 km; their ramps and decks are drawn as road, as wide as the road they join (`road` of `span`), and nothing wild grows on them. The cloth is there from 190 km, in full from 80 km.
- **Woods.** At every place of `source.trees` stand one grown tree and, within 8 m, two younger ones, or a closed wood would be a park. The younger ones come from the land's worker too, on its exact ground: `source.trees(face, 9, i, j, urgency, true)` gives them as
  `young`, asked for only near the eye (each look at the water costs time). How many tufts and stones there are is the same on every device. For each square a row for each of them goes to the graphics chip once and
  is worked out again only when its towns, its own stretches of road or its forest changed; what stands near the eye is gathered anew as the camera moves. A square whose neighbour is not there yet thins out towards it.
  Needle or broad is decided by latitude and height (`needles` in `shaders/region.js`), never by the hour; broad trees and larches turn in autumn, by the calendar and the cold together: `shaders/season.js` (`...seasonOf(ctx)` among the uniforms, `falling(d.z)` from `SEASON_GLSL`), 0 in spring. Whoever paints woods from afar should use the same share, the same `falling` and the mean of `leafOf`.
  Where it freezes broad trees are bare: `boughs()` of `props.js`, each branch turned to the eye, and farther off the picture of those. A crown as wide as two fifths of the picture that stands before what is looked at makes way (`TREE_VERT`).
- **Snow** on fields, yards and the worn ground of towns is the ground's own: where it lies the paint goes, down to faint furrows. How much lies at a place is `whiteAt(direction, metres above the sea)` in `shaders/region.js`, the very sum with which the globe whitens
  its ground (`pack` in `globe-surface.js`: change both or neither); never the byte of the cell alone, or at the edge of the snow the ground is white and roofs and trees are not. Every house, field and street asks it where it stands (`snowAt`), not at the seat; a little snow shows more on roofs than on grass.
- **Ruins** are shapes of their own (`fallen(kind)` in `props.js`): walls broken at odd heights, open to the sky. A house that comes down sinks into the heap that grows.
- **Trodden earth** is a soft spot round each house, not a disc round the seat, so it never lies across a river. **Fields** go by the calendar, `uPhase` of `shaders/season.js`: sown in spring, ripe at the end of summer, bare in winter; near the equator each strip has a year of its own.
- `tests/viewer_region.mjs` measures the shapes and every bridge of a recording without a browser. The probe's `up` of a house or mill counts its walls, which go on down into the ground (and up to .6 m of a mill's into the bank).
- `ctx.region`: `town(uid)` -> `{uid, dir, X, Z, up, radius (m), plan, counts}` or null, `counts[cat]` being how many of each category stand now (fractions while one is going up); `yard(uid, design, copy)` ->
  `{x, z, up, yaw, kind, r}`; `place(uid, x, z, out)` -> unit vector; `kindOf(design)` (= `sortOf`); `settled(uid)`; `stats`; for the count of memory `woods` `{squares, most, bytes}` and `plans` `[now, most]`. There is no `K` any more.

## Town plans (`viewer/js/town.js`): owner "town"

*The code is in the repository (`source.town` works). If you need something else, write it under "Wishes" below.*
```js
import { at, foot, route, Cleared, homes, CAT, MAX, KIND, PAINT } from './town.js';
const plan = await source.town(S.get(uid), uid, urgency);   // S = seats(data.sites). Laid out in the land worker, like a way or fields; null for a drowned town
source.on((land, changed) => { ask again; keep the old plan until the new one is there });      // same land there, same plan
```
One plan for the whole life of a town, whatever is asked first and wherever the camera is. As before every thing has a category and an index and is there while the count of its
category exceeds the index: a town grows outwards by raising numbers. **All in metres round the seat** (`land.seat`): x east, z south, yaw about y, 0 looks to +z, `up` metres above the
sea of the ground right there: draw at `groundRadius(up)`. No `K`. `at(plan, x, z, out)` -> unit vector; `foot(plan, dir)` -> [x, z]. `plan.X, plan.Z` are the axes, also right at a pole.
- `items`: `[kind, x, z, yaw, size, height, cat, index, seed, up]`, the kinds of `props.js`. No bridges: those are the crossings of the ways (flows).
- `streets`: `{pts: [[x, z, up, on, go]..], width, cat, kind: 'road' | 'lane' | 'path'}`: lines to draw as **one ribbon each**, rounded at the ends (region). The stretch to point k is there while the
  count of `cat` exceeds its `on`. A street of kind 'road' lies exactly on the last stretch of a real road between towns, so its paving simply covers the road that flows draws (same middle line, a little wider).
  `pts[0]` is the end nearer to the hearth and `on` never falls along a line. So at any count the streets hang together from the hearth outwards. Paths belong to a work (`cat` 2 to 5, or 7 for the pit); each begins on the bare
  earth of its yard, 6 m from the middle, and goes the shortest way to the hearth, over the grass or on by what is trodden already. Its line goes on
  under the street all the way to the hearth, so it never hangs on a road that has no house yet (`tests/picture/paths.mjs`). A street of the town comes together with the house at its end, stops 4.5 m before that house's
  door and goes on to it as a path; every house and store has such a path (`door: true`, `cat` and `on` of the house). So no street ends in the grass, however many live there (`tests/picture/streets.mjs`). `on` is a whole number. `go`: from how
  many homes on another street goes on from this point: up to then a street that ends here narrows to the path, from then on it keeps its width. Two roads that come in side by side are one street until they part by more than 9 m. Narrow ones come first in the list: paint in this order.
- `idle`: like `items` (kinds `pile`, `stack`, `heap`): what lies in the middle of a yard as long as no machine is drawn there. *region* leaves it out where one is (`aside.js`). One or two more things at the edge of a yard are plain `items`.
- `paint`: `[type, x, z, yaw, length, width, cat, index, seed, up, until]` for yards, squares, gardens (`green`), fields, pits. A field whose place is wanted by houses later is gone when the count of
  homes exceeds `until`; `plan.eaten[homes]` says how many are gone, to be added to the count of fields tilled.
- Heights: a mill's `up` is .62 above its river's `level`, and its wheel (local +x) dips into the water; a jetty lies .3 above the level, a boat on it. `FOOT[kind]` = `[x0, z0, x1, z1]` at size 1 is the ground a thing
  is given: shapes in `props.js` must stay inside it.
- `works[cat]`: `{x, z, yaw, up, r, gate}`: level places kept free for machines (r = 8 m), near to what they need; the path leaves it at `gate`. At the water also `level` and `half` of the river; yaw + 90 degrees (local +x) looks at
  the water, the middle is 10 m from its edge, and 9 m to each side along the bank are free. A town by a river nearly always has 4 to 8 places at the water, however the river runs; if none: there `works[2]` lies by a street, without `level`.
- `aside.js`: what steps aside for whoever looks at a town. `hides(box, eye, spot)`: does a house hide the spot, or stand about the eye? `new Aside().update(..)` once a picture; `uniforms` and `ASIDE_GLSL`
  (`goneOf`, `idleOf`) for the shaders. A house goes as a whole, platform and shadow too, within a third of a second, and nothing is cut through.
- `walk`: the streets as a connected graph with heights; `route(plan, from, to, counts)` -> `[[x, z, up]..]` along them, from door to door and over decks; `up` is null beside the streets (take the
  ground's). Ask once per walk: about 1 ms.
- `new Cleared(plan).at(x, z, counts)` -> '' | 'house' | 'street' | 'field' | 'garden' | 'works': what trees and grass must keep off. `plan.wide`: metres from the seat to the farthest thing.
- Also: `doors` `[x, z, street point, cat, index]`, `pit` `{x, z, r}` or null, `shore` (where the path meets the water, or null), `far[homes]` (how far the houses reach), `homes`, `fields` (how many have room).
- Nothing is built beyond the river, even where a road crosses it. A road that only passes near the town is kept clear, not drawn.
I need: from *region* the ribbons, and that nothing is placed by any other rule; from *flows* the ways' ribbons at true width right up to the seat, and all bridges and ferries; from *near* that machines use `works`
and people `route`. I add one small job `town` to `land/worker.js` and `land/index.js`.

## Near: machines, their crews and the people in the streets (`layers/machines.js`, `layers/people.js`, `machine/`)

I draw, and answer the probe for: `machine`, `person`. A machine is as big as the workshop has it (a block is one metre, so up to 6 x 4 m and 5 m high), a person 1.6 to 1.75 m.
- **No far version is needed from anybody.** The real machines of the town nearest to the focus are drawn from where five metres are 2.6 px, whole from 4.4 px, and people from 1.5 px tall, whole from 2.6 px;
  they come in dissolving pixel by pixel over a factor of 1.5 in distance, at the place and size they keep. Please draw no stand-in for the machine itself: the sheds, mills and furnaces beside it are yours.
- **Where**: the places `works[cat]` of the town's plan (`source.town`; without it a stand-in of my own, `Site.yard`). I ask for a circle of 8 m (`r`) with nothing in it: no paint thicker than a tint, no house, tree, bush or street.
- **How many**: the same on every device. For k machines of one design min(3, ceil(log2(k + 1))) are shown (`copies` in `machine/site.js`; region.js sets up as many yards), at most `MANY` in a town, and the same people.
- **Water machines stand in a dock**: a cutting in the bank, open to the river, so that the river itself runs under their wheels (these reach to the bottom of the frame, .3 m below the water). The
  machine stands on a boarded floor kept dry by planks, 3 to 4 m below the grass. While a dock is there I give the globe's mesh a copy of its own material that leaves out every point of the ground
  within a dock's outline (`Cut` in `machine/shade.js`). `plan.docks` lists them. From afar the ground is drawn coarser and may lie above the walls: a lip of earth on them (`lip` in `machine/pit.js`) is kept as high as `ctx.globe.up`. For this to work:
  - The water in a dock is the river itself (`machine/inlet.js`): a sheet from under the wheels to the middle of the stream, painted by the globe's own `WATER_FRAG` with the globe's own uniforms, so it has the river's colour, ice, night
    and look under a measure. *globe*: please keep the mesh name 'rivers' and the words listed in `WORDS` there; `tests/picture/yard.mjs` fails when they go.
  - *globe*: the mesh of the ground keeps the name 'ground', and its fragment shader an `in vec3 vRel` (the place from the eye) and one last `void main() {`. If that changes the docks fill with grass. A copy made of the material at another time than the start must share the same uniforms.
  - *region*: nothing flat may be drawn over the pit after the ground. With the ground cloth inside the globe's own shader that is so already.
  - *town*: `works[2]`: I take the nearest stretch of bank and put the dock there: 9 m along the river to each side and 11 m back from the water's edge must be free of houses, streets, trees, boats and jetties. The place itself
    10 m from the edge, please, and the mill house (region's, with no wheel of its own if you can) beside the dock, not between it and the river. At least 20 m from bridges, at most 200 m from the seat.
  - *region, town*: which machine is a water machine: `import { sortOf } from './machine/compile.js'` (no three.js) -> 'water' | 'wind' | 'fire' | 'crew'. The old `kindOf` in region.js called many a water mill 'crew' and put it on dry land with a stream of its
    own, as in the owner's picture; please make `kindOf = sortOf`, so that sheds and machines agree. The nth machine of a sort has `works[cat][n]`, counted first over the first copy of each design in the order of their ids, then over the second copies (`wanted()` in `layers/machines.js`).
    Only a `works[2]` with `level` gets a dock; if none has, I look for a bank myself, and a town without any keeps the machine dry on land, its wheel still.
- **A growing planet** has its files read again every second (`data` {name}), mostly unchanged. Whoever listens must not throw away what still holds: I take down only a machine whose own drawing is another now.
- `ctx.workshop` (null when no yard is up): `{uid, group, site, height(x, z), local(dir, out), machines [{design, m, x, y, z, yaw, r, dock}], eye, focus, dist, px}`: a frame in metres round the town's seat, x along `plan.X`, z along `plan.Z`, y up in drawn metres (`machine/site.js`).
  **For everybody with a flat frame about a town**: a plan's x and z are metres at the level of the sea (`dir = Y + X x M + Z z M`). A group that stands at the town's height must be scaled by `M * R0` along X and Z, `R0` being its radius; with a plain `M` things stand up to .7 m beside their place.
- **Where people are** follows from the recording and `view.time` alone. Home, trade and post at a machine hang on who they are; the day is cut into turns of 34 to 106 s and the goal of turn k is worked out from k (`decide`). Who comes to a town
  finds everybody where they would be had one watched all along (`arrive`; a few who are on walks longer than a turn may be some way off, at most 1 in 10). A still picture is always second 100 of that clock. `tests/picture/crowd.mjs` watches this.
  Long ways are worked out bit by bit: `Site.y`, `bank` and `way` throw `LATER` after the time `site.until`, and get further at the next try.
- **When the land changes** the yard asks whether its own ground did (`source.touched`) and whether the town's plan still says the same (`alike` in `machine/site.js`): if so nothing is set up again. If the seat moved, machines and people keep their place on
  the planet (`ctx.workshop.shift` leads from the old frame to the new); who stands dry and free walks on from there, the others fade away and come again. `tests/picture/near-4.mjs` watches this, and that no window is so tall that machines are cut off while they can be seen.
- **The yard waits for the ground.** `ctx.workshop.landed` is 0 until the squares under the town are as fine as they will be from here, then goes to 1, and stays. `coarse(ctx.globe, [x, y, z])` in `machine/landed.js` answers that for any place: does a coarser square still stand in there? Its river may lie some ten metres beside its bed.
- `ctx.crew.where(personId, out)` -> unit vector of a named person now, or null.
- **What I use of others**: `plan.walk`/`route` and `Cleared` (town), `region.town(uid).counts` (who may live in a house that stands), `surface.metres(p)` (globe: what is drawn, close up), `land.water` and `along` (land),
  `ctx.roads.crossings` for decks if `route` does not already give their heights.
