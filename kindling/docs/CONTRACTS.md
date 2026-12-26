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
  n_frames, frames_per_chunk, chunks:[path...], land:[{frame, path}...], fields:[{name, lo, hi, log:bool}...],
  site_fields:[...], person_fields:[...], names:{jobs,plan,events,parts,orients,effects,temper,props},
  mats:[{slot, alive_from_frame, text, props[], src[]}...], summary:{pop:[per frame], sites:[per frame], machines:[per frame]},
  events:"events.json", designs:"designs.json", cast:"cast.json", why:"why.json"|null}`
- `land_XXXXX.bin`: Int16 height (m) [C], then Uint8 [C] plate, Uint8 [C] river size (0..255, log scale). A new one is
  written when god edits, quakes or eruptions change height noticeably.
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
`land(i)`, `events`, `designs`, `cast`, `sites`, `why`, `mats`. Decoding happens in a worker. World units: planet radius = 1.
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
