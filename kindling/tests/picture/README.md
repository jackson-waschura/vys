# The picture exam

Does the viewer draw what [the laws of the picture](../../docs/CONTRACTS.md) say? The exam opens the real page in a browser, stops its clock, stands at chosen
places, heights and hours of recorded planets, and measures what was drawn: colours, a flat mask of each kind of thing (`ctx.probe`), depths, and
the list of things. And is the exam itself worth trusting? For that the viewer is broken on purpose, one fault at a time, and the exam must notice: see the table below.

## How to run it

```sh
cd kindling
node tests/picture/selftest.js                 # every check against a good world and a bad one, drawn with a pencil. A second
node tests/picture/sabotage.js --check         # do the faults of the table still fit the program? A second

# the roads of crowded planets, found beforehand (minutes, once for each state of the land module); see --books in tools/picture_exam.js
# the exam. Two shards side by side; run a line again to go on where it stopped, --again forgets what is done
tools/look.sh node tools/picture_exam.js --set fast --shard 1/2 --minutes 60 --books <books> --out <out>
tools/look.sh node tools/picture_exam.js --set fast --shard 2/2 --minutes 60 --books <books> --out <out>
node tools/picture_exam.js --table --out <out>             # what was found, worst first, with pictures in <out>/pictures
node tools/picture_exam.js --sheet --out <out>             # contact sheets, for eyes
tools/look.sh node tools/picture_exam.js --only "bridges from above,camera" --out <out>        # single jobs, by any part of their names (--list), in this order

# break the viewer in a copy and see who notices. --clean: the out of an exam of the sound viewer, so that what fails anyway does not count
tools/look.sh node tests/picture/sabotage.js --run low-deck,giants --clean <out> --books <books> --out <bad> --first
node tests/picture/sabotage.js --make low-deck /tmp/broken      # a broken copy to look at
```

The fast set takes about four hours of software rendering on one browser, two with two; the full set (all places, tilted ladders, seasons, a desktop, a sharp phone) much longer.
Everything that opens a browser belongs behind `tools/look.sh`. `pytest tests/test_picture.py` runs the two short tests; with `KINDLING_EXAM=fast` the exam as well.

## What is checked

| Law | What is measured | Where |
| --- | --- | --- |
| 1 one place | two neighbouring heights, laid over each other: rivers, roads, coasts, houses, woods lie in one place; the same place reached by another way and at each quality; the map's mark on its town; one dot to the point against two | `ladder/`, `zoom/`, `route/`, `flaws/sabotage` |
| 2 one size | the sizes in the lists are life-size and do not change with height; and what is drawn is as large as the lists say, from 120 m and from 2 km | `close/`, `zoom/`, `flaws/sabotage` |
| 3 detail only refines | nothing larger than 3 px comes, goes or jumps from one height to the next; rivers and roads known from close by are there from afar; what is told is drawn, straight down and leaning | `ladder/`, `zoom/`, `flaws/sabotage` |
| 4 one land | the drawn ground is the ground things stand on; rivers fall, lie below their banks and end in water; every road comes unbroken into its towns, every great river to the sea, no river turns back beside itself, on all planets of the newest rules that have a book (plain Node); no seam at the edges of the cube | `close/`, `seam/`, `flaws/land*`, `flaws/water`, `flaws/globe*`, `flaws/ground` |
| 5 water is respected | no road, field, house, tree or traveller in water; roads that meet a river, found by the land and judged by the masks; decks over the water, in line, dry at both ends; carts on roads; no house or tree in a road; boats as large as told, afloat and never on land; jetties and landings at the water | `close/`, `flaws/flows*`, `flaws/sabotage`, `flaws/water`, `flaws/land-whole` |
| 6 no special place | thousands of gestures without a browser; a thumb across each pole; straight on over each pole with the arrow key | `camera`, `pole/`, `flaws/sabotage` |
| 7 land stays put | the same place in other years and seasons | `time/` |
| 9 still fast | our own work for a picture, without the drawing, on this machine | `flaws/sabotage`, `flaws/region*` |
| looks | no holes, no sparks, no flicker; towns shine at night; machines turn, carts go at a walk; names and signs do not lie on each other, do not blink, do not leap and do not drift off their ground while the map is slid, widened, shrunk, turned, or time runs, on a phone and on a desk, and the same view shows nearly the same names by every way; the mouths of great rivers are round; words, cards and measures | `flaws/*` |

Files: `checks.js` the judges, `image.js` pictures as numbers, `places.js` where to look, `page.js` the part inside the page, `flaws-*.js` and `*.mjs` a check for every flaw that eyes once found
(picked up by themselves), `flaws-sabotage.js` those that were written because a fault from the table got past all the others, `selftest.js`, `sabotage.js`.

## What is not checked

- **A real phone.** Software rendering here has no precision limits of a phone's chip, no heat, no frame rate, no fingers. `our own work for a picture` counts script alone.
- **Most of the way between two pictures.** The exam's page fades nothing in: it draws the end of every change at once. Three jobs look at a page that lives like the owner's: `the page of the owner` (three quiet seconds after arriving), `flaws/arrive` (a fast flight to a town
  that was never seen, while its answers trickle in: does the river lie where it will stay, does what belongs to the water stand there) and `flaws/names`, `flaws/names-2` (the map moved in every way; `names-move.mjs` does the same with made-up countries, without a browser). Their clock is set by hand. How long the owner waits, and whether a flight looks smooth, nobody measures.
- **Most of the planet.** The fast set stands at a dozen places of six planets, most of them at Brashiog. A fault of one particular mouth or pass is found only if a plain Node test walks the whole land (`land*.mjs`, `town.mjs`, `streets.mjs` do).
- **Boats** are judged on two crossings of two planets, by day, from above. Whether their wake or their way round a cape looks right is for eyes.
- **Beauty.** Nothing here knows whether a wood is lovely. Look at the sheets.
- Sound, the text of panels beyond their places, screens narrower than 360 points, other browsers.
- Fixed numbers of one recording (`runs/tot`, moment 370) stand in `flaws-sabotage.js`: the depth of a footing, how much wider eaves are than walls. Who changes a house on purpose measures them again (`TELL=1` prints them).

## Lessons for whoever writes a check

- **Nothing to measure is a failure, not a pass.** Houses half as large again ran into each other, none stood alone, and the check that measures single houses fell silent. A check of grass on roads had looked at no road since the land was mended. No bridge had been
  looked at from above in the fast set, so nothing judged decks. The place called `mouth` lay in a meadow since rivers find their own way. Each check now says how much it needs to see.
- The lists (`probe.items`) come from the same numbers as the picture, but not from the shaders: a fault in a shader shows in masks alone.
- **Read why it failed.** `uphill` stood in this table as noticed by `land.mjs`. That script had failed for a reason of its own (it depends on the speed of the machine) and had not seen the fault at all. A failure counts only if the same check passes on the sound viewer and its words fit the fault.
- **A check that never judged says nothing, and a self-test can hide it.** "River below its banks" read the height of the bank from a picture that holds the river alone. Its self-test handed it both in one, and all was well; on the real page it could not judge once.
- **Ask whether the measure is what the eye sees.** A town in the snow was compared with a wide ring that held a river and deep shade; the corner of a mouth had to be straight as a ruler for 20 m, which a sharp corner on a ragged coast never is: it found one in four.
- Whoever only looks where the program says a bridge is will never see the bridge that is missing.

## The faults, and who noticed

All noticed. Each was put into a copy by itself and tried with the jobs named with it in `sabotage.js` (the likeliest first, stopping at the first that noticed), not with the
whole exam; what the sound viewer fails too does not count. The first six are what the owner saw on the phone. "Got past" names jobs that looked and did not notice: that is why `flaws-sabotage.js` exists.
Numbers of houses, trees and roads that "steady" speaks of are pixels; "of it" are shares of 1.

| Fault | What is wrong then | Who noticed | How much, and what is allowed | Got past |
| --- | --- | --- | --- | --- |
| `grows` | houses grow with the distance of the camera | steady house (`ladder/tot/Brashiog/quick/3`); `flaws/sabotage/things are drawn as large as they are told` finds no house standing alone any more | 20, at most 3 | |
| `second-river` | above 5 km rivers are drawn by a formula of their own | steady river (`ladder/tot/Brashiog/quick/2`) | 59, at most 3 |  |
| `straight-river` | below 1 km a river runs straight through each square of ground | steady river (`ladder/tot/Brashiog/quick/3`) | 40, at most 3 |  |
| `drowned-roads` | roads do not ask where water is: no bridges, the road on the river bed | no road crosses a river without a bridge (`flaws/sabotage/bridges from above`) | 1, at most 0 | `close/tot/Brashiog`: no picture of it had a crossing |
| `pole-wall` | the camera stops 6 degrees before the poles | nothing stops at a pole (`flaws/sabotage/straight on over the poles`) | 41, at most 0 | `pole/`, whose thumb holds the ground |
| `north-up` | below 700 km north is always up, so that it whirls at the poles | the picture does not turn at a pole (`flaws/sabotage/straight on over the poles`) | 180, at most 0.5 | `pole/`, whose thumb holds the ground |
| `river-40m` | below 5 km rivers lie 40 m to one side | steady river (`ladder/tot/Brashiog/quick/2`) | 436, at most 3 |  |
| `river-of-the-phone` | rivers lie 12 points of the screen off on sharp screens only | a sharp screen shows the same river (`flaws/sabotage/a sharp screen shows the same map`) | 1, at most 0.06 |  |
| `tier-town` | a town stands 9 m further east on each better quality | same at every quality: road (`route/tot/Brashiog`) | 1.18e+04, at most 6 |  |
| `visit-order` | a town is turned by how many towns were visited before it | same by another way: field (`route/tot/Brashiog`) | 516, at most 6 |  |
| `mark-off` | the ink spot of a town lies in the middle of its cell, not on the town | the mark of a town lies on the town (`flaws/sabotage/the mark lies on the town`) | 99, at most 4 |  |
| `road-drift` | from above 2 km roads lie 60 m to one side | steady road (`ladder/tot/Brashiog/quick/3`) | 189, at most 3 |  |
| `coarse-coast` | the shore of coarse ground lies two points further inland | steady sea (`ladder/tot/Brashiog/quick/1`) | 59, at most 3 |  |
| `bare-lanes` | the trees stand back for a road that is all but gone as for a new one | a straight line in a wood (`flaws/region-5/no straight line in a wood, tot`) | 1.85 to 2.71 times what the lines beside it stand out, at most 1.5 | everything before: it was seen by eye |
| `bald-edges` | no tree within 5 m of the edge of its square | a straight line in a wood (the same job, `tot` and `citlixco2`) | 2.23 and 1.72 times, at most 1.5 | |
| `trees-1.6` | trees 1.6 times as large as they say | trees have other colours from afar (`flaws/region-4/a far tree is the near one, citlixco2`) | 10.1, at most 9 |  |
| `houses-1.5` | houses half as large again as they say | roofs are as high above the ground as told (`flaws/sabotage/things are drawn as large as they are told`) | 3.37, at most 0.7 | both `close/` jobs |
| `giants` | people 2.6 m tall | drawn as large as told: person across (`flaws/sabotage/things are drawn as large as they are told`) | 1.53, at most 1.2 |  |
| `wide-roads` | roads twice as wide | country roads are drawn as wide as told (`flaws/sabotage/no tree in a road`) | 2.34, at most 1.25 | `one road until it forks`; `close/` noticed loose ends only |
| `machine-1.4` | machines 1.4 times as large as the workshop has them | told and drawn: machine (`close/tot/Brashiog`) | 3, at most 0 |  |
| `pop-streets` | the streets of a town come at once at 1.6 km | steady road (`ladder/tot/Brashiog/quick/3`) | 161, at most 3 |  |
| `pop-trees` | a tree ends 900 m from the eye, and no smear of wood takes its place | steady tree (`ladder/tot/Brashiog/quick/3`) | 108, at most 3 |  |
| `far-roads-gone` | above 12 km no road is drawn | steady road (`ladder/tot/Brashiog/quick/2`) | 499, at most 3 |  |
| `cube-edge` | each face of the cube is 5 % darker than the one before | `sunk-ground` | the ground is drawn 2.5 m lower than things stand | drawn ground is real ground (`close/tot/mouth`) | 2.5, at most 1 |  |
| `floating` | houses float 1.5 m above the ground | roofs are as high above the ground as told (`flaws/sabotage/things are drawn as large as they are told`) | 1.36, at most 0.7 | both `close/` jobs and `flaws/near-4` |
| `uphill` | the valleys of rivers climb and fall by 3 m on their way | the valley runs down with its river (`flaws/land-downhill`) | more than 5 of 100 banks over 3 m above the water; the sound land has 0.1 | `land.mjs`, `land-lines`, `land-rivers` |
| `old-recordings` | a recording without `down` has no rivers | hardly a river was there to look at (`flaws/land-downhill`) | under 100 rivers asked; the sound land has 1282 | noticed before only by what follows from it: roads as steep as stairs (`land-lines`) |
| `low-deck` | bridges lie 1 m under the water | deck above water (`flaws/sabotage/bridges from above`) | 2.16, at most -0.2 |  |
| `cart-beside` | carts drive 7 m beside the road | carts on roads (`close/tot/Brashiog`) | 1, at most 0 |  |
| `trees-on-roads` | trees grow on the roads | no tree stands in a road (`flaws/sabotage/no tree in a road`) | 18, at most 0 | `close/` and `flaws/region-2/nothing grows on a road`, which stood where no road was |
| `turned-deck` | bridges stand 25 degrees askew to their road | deck ends (`flaws/sabotage/bridges from above`) | 2, at most 0 |  |
| `breathing-river` | rivers are twice as wide in one season as in another | still in time: river (`time/tot/Brashiog`) | 2.31e+03, at most 6 |  |
| `still-machines` | no machine turns | machines turn (`flaws/sabotage/machines turn`) | 2.25, at most 1 | `close/`, `flaws/near*`, `flaws/crowd`, `flaws/ui2/machines` |
| `racing-carts` | carts go ten times too fast | a cart walks (`flaws/flows/carts keep their hour`) | 14.2, at most 1.8 |  |
| `standing-carts` | carts stand still | carts get on (`flaws/sabotage/carts get on`) | endless, at most 1 | `flaws/flows/carts keep their hour`, which only asked whether they go too fast |
| `never-arrives` | outside of tests houses never fade in: the exam sets the page to `shot`, the owner does not | the page of the owner shows the same house (`flaws/sabotage/the page of the owner shows what the exam sees`) | 1, at most 0.08 | `close/`, `flaws/globe/arrival`, `houses on every phone` |
| `slow-pictures` | every picture takes 40 ms of work | our own work for a picture (`flaws/sabotage/pictures are made in time`) | 42.7, at most 5 |  |
| `dark-nights` | no lamp is lit in any town | a great town shines (`flaws/globe/night in a great town`) | 1.39, at most 1 |  |
| `short-sight` | when the camera is tilted, trees and houses beyond 400 m are missing | drawn as far as told, leaning: house (`flaws/sabotage/leaning, all is drawn`) | 1, at most 0.12 | both `close/` jobs |
| `huge-boats` | boats twice as large as they say | drawn size: boat (`flaws/water/boats on their way tot`) | 2.05, at most 1.25 |  |
| `boats-ashore` | boats go on over land where the sea ends | boat in the water; on the ground: boat (`flaws/water/boats on their way tot`) | 1, at most 0.03; 10.8, at most 0.3 |  |
| `no-boats` | no boat is ever drawn, and none is told of | boats are there to be judged (`flaws/water/boats on their way tot`) | 3 too few |  |
| `high-water` | rivers are drawn 2 m above their level | river below its banks (`flaws/water/bridges and banks tot`) | 4.35, at most 0.36 |  |
| `river-comes-late` | on coarse ground a river runs beside its bed, and jumps there after one has arrived | the river does not jump when a town is there already; what stands at the water stands there from the first (`flaws/arrive/arriving at Rhyniog`) | 34, at most 3; 11.5, at most 6 |  |
| `flying-boats` | boats go 2 m above the water | boat at the surface; on the ground: boat (`flaws/water/boats on their way tot`) | 1.16, at most 0; 2, at most 0.3 | a first try, boats 2 m under the water, broke nothing: the height is held at the level of the sea |
| `town-ablaze` | the lamps of a town make its ground as light as day | a town by night is no day of its own; night in a great town stays night (`flaws/globe/night in a great town`) | 1.77, at most 0.5; 144, at most 95 |  |
| `bare-towns` | the streets, yards and gardens of a town are not painted | town from the country round it (`flaws/town/a town is found`) | 10.4, at most 1 |  |
| `beaded-goods` | the line of goods changes its colour every few metres | a line of goods has one colour (`flaws/ui3/words-goods`) | 0.30, at most 0.04 |  |
| `light-nights` | in the dark the land keeps two thirds of its daylight | night in a great town stays night (`flaws/globe/night in a great town`) | 127, at most 95 |  |
| `seam-line` | a dark line two pixels wide lies where faces of the cube meet | no join between the faces; no line along a join (`flaws/ground/join`) | 4.76 and 6.76, at most 1.3 |  |
| `emerald` | shallow water is green | shallow water is blue (`flaws/ground/bay`) | 42, at most 12 |  |
| `sandy-snow` | snow is beige | snow looks like snow (`flaws/ground/white snow near`) | 27, at most 10 |  |
| `grey-snow` | snow is as dark as wet stone | snow is bright (`flaws/ground/white snow near`) | 1.2, at most 1 |  |
| `late-squares` | squares still being worked out when a god lifted the land are taken for the new land | squares show a land that is no more (`flaws/land`) | 14 to 18 squares in each of four runs, none | the same script while it counted squares as on their way that nobody waited for any more: one run in two |
| `old-squares` | squares of the land before a god lifted it stay | squares show a land that is no more (`flaws/land`) | 302 squares, none |  |
| `short-roads` | every road ends a few points before the town | a road does not come into its town (`flaws/land-whole`) | none is allowed |  |
| `lost-piece` | one piece of every road is not drawn | a piece of a road is missing (`flaws/land-whole`) | none is allowed |  |
| `short-rivers` | rivers end a kilometre before the sea | a great river ends in the open (`flaws/land-whole`) | none is allowed |  |
| `inland-landings` | the landing stage for the sea stands up the road | a landing lies inland (`flaws/land-whole`) | none is allowed |  |
| `dry-jetties` | the jetty of a town stands in the meadow | what belongs in the water stands on dry land (`flaws/land-whole`) | none is allowed |  |

What this does not prove: that a fault of a kind nobody thought of is noticed, nor that a small one is. The faults here are plain to the eye; how small each may become before it gets past was not tried.

## The exam of the sound viewer

The fast set, all 163 jobs, on the viewer of commit 69a1a07: 343 of 360 checks pass. It took several turns, and a few jobs were run again after their check was mended. The 17 that fail, with what has become of them since:

| Check | How much, and what is allowed | Where |
| --- | --- | --- |
| no bank is cut off with a ruler at a mouth | turns of 79 to 156 degrees at once, 70 | the check is new: 13 of the 18 mouths it looks at on `tot`, `denokene`, `citlixco2`, as sharp as canals. Seen by eye too |
| told and drawn: works | 1 weir missing, none | `close/tot/Brashiog`, 120 m |
| steady works, steady tree | 7 and 11 px, 3 | `ladder/tot/Brashiog/quick/3` and `quick/4` |
| colour pop | 47, 34 | `quick/4`, 0.5 km |
| night in a great town stays night | 108, 95 | Thishand, 1.2 km |
| snow is bright | 1.3 x too dark, 1 | by Xaraptlan, 0.18 km |
| no join between the faces | 1.315, 1.3 | 0 45, 30 km |
| `land-rivers`, `streets`, `town` | one law or two each | rivers side by side (denokene); streets side by side and a steep way; a path that goes round |
| `land-whole` | a road leaps up or down; a river turns back beside itself | new, mended since: the terrace of an empty place for a town had filled the valley, and courses swayed aside by more than the radius of their turn. The road over the gorge on `molorel` at 37.256, 105.777 (24 m within 7 m); hairpins on `molorel` at 32.381, 132.026 and -47.260, 160.387, on `citlixco2` at -35.370, -138.479, on `slandezina2` at 27.844, 10.489 (151 to 169 degrees, 150 allowed; the other bends of seven planets stay under 140) |

Four of the 17 were faults of the check, not of the picture, found by looking: the town in the snow is plain to see (its hue steps by 13 to 22 all round its rim, 99 of 100 other places by less than 5), the line of goods had been read on its dark rim, the columns that were
sharper than others by the join were glints on the waves elsewhere, and `land` depended on the speed of the machine. Each now measures the thing itself; no limit was raised. "River below its banks" and the checks of boats are judged now, and pass.

The mouth check was fitted by looking at the pictures of 42 mouths of `tot`, `denokene` and `citlixco2`, nearly all of which are cut off square, and at 28 of a viewer in which they had been rounded: there 26 pass, and the two that fail have a sharp corner still. Rivers less than 24 m wide are not asked.
| `restless-names` | a name goes wherever there is room at the moment, and comes back when there is again | a name does not blink while the map moves slowly (`flaws/names/names while panning khumavel`) | 4 times one name, at most 1; 44 blinks in all where the sound viewer has a handful | |
| `leaping-signs` | what changes sides is moved over and does not come up anew | names and signs move with the ground (`flaws/names-2/names while moving khumavel`) | 16 leaps of up to 70 px, at most 0 | |
| `lagging-names`, `tiny-names` | names follow their ground late; letters of 12 px | names and signs move with the ground; names are large enough (both `flaws/names-2/names while moving khumavel`) | 448 leaps, at most 0; 12 px, at least 13 | |
| `names-without-room`, `names-on-names`, `first-come` | no room to spare is asked; names do not mind each other; the greater does not come first | `names-move.mjs`, without a browser | 13, 24 and 17 laws broken with seed 11, at most 0 | |
| `nameless-capital` | the greatest town goes without its name as long as the map moves | the three greatest nameless on the way (`names-move.mjs`) | 14 % of a climb, at most 5; 48 % of a fast one, at most 20 | |
| `unsettled-names` | when the map comes to rest, whoever came first after a fast journey keeps its place | the greatest gave way to smaller ones; the same names by another way (`names-move.mjs`) | 2 to 5 laws broken with each of the six seeds, at most 0 | |
| `leaping-figures` | a figure of power that changes sides is moved over and does not come up anew | names and signs move with the ground (`flaws/names-2/figures of power while moving tot`) | 88 px, at most 3 | |

`names-move.mjs` asks of six made-up worlds (`SEED=11` of one alone; all take some minutes). Its placing was mended with these six in view; five others (5, 42, 500, 31337, 77), tried once afterwards, kept all its limits too.
