# Kindling

A small random planet where peoples invent their own industry out of physical parts. Nobody wrote a tech tree: there
are 22 generic parts, materials with physical properties, and a bench that measures what a contraption really does.
You set the planet up, meddle with it, and scrub through its history from orbit down to a turning wheel.

## Run it

You need [uv](https://docs.astral.sh/uv/) and a browser. From this folder:

```bash
uv sync                                        # any computer, runs on the processor
uv sync --extra cuda                           # Ubuntu with an NVIDIA card

uv run python -m kindling.server --seed 7 --tier small
```

Open http://localhost:8787. The planet grows while you watch, and you can act on it.

The first start of each size has to compile, which takes minutes. Later starts reuse that work. JAX may print "Very slow
compile" meanwhile; that is harmless.

| Size | Map cells | People at most | Towns at most |
| --- | --- | --- | --- |
| `test` | 1,536 | 1,024 | 64 |
| `small` | 13,824 | 8,192 | 256 |
| `laptop` | 55,296 | 32,768 | 1,024 |
| `desktop` | 393,216 | 262,144 | 8,192 |
| `full` | 1,572,864 | 1,048,576 | 32,768 |

**Only `test` and `small` have been run as whole planets so far.** Nothing has been run on an NVIDIA card or a Mac yet.
Find out what yours can do, starting small:

```bash
uv run python tools/bench.py --tiers small laptop desktop
```

It prints milliseconds per simulated week, memory, and whether a rerun gives exactly the same planet. On a Mac, use the
processor version; JAX's Metal support is experimental and has not been tried here.

## Watch your desktop's planet on your phone

```bash
uv run python -m kindling.server --seed 7 --tier laptop --lan
```

Then open `http://<your computer's address>:8787` on the phone. There is no password: anyone on your network can watch and act.

## Overnight, and afterwards

```bash
uv run python tools/play.py --seed 11 --tier small --years 300 --out runs/eleven    # record without a browser
uv run python tools/play.py --info runs/eleven                                      # the best stories
uv run python tools/play.py --resume runs/eleven --years 100                        # carry on
uv run python -m kindling.server --resume eleven                                    # look at it
uv run python tools/why.py runs/eleven --hunt 6                                     # who really made the difference?
```

`tools/why.py` reruns history without one person, and again without somebody else from the same place, and compares.
Use the same version of the code that made the recording: a changed simulation cannot replay an old one.

## Find your way around

- `docs/CONTRACTS.md`: how the parts fit together, the recording format, the rules every part keeps.
- `src/kindling/`: the simulation. `workshop` measures machines, `invent` thinks them up, `lead` is who follows whom.
- `viewer/`: the picture, plain JavaScript and three.js. `viewer/sim` is the simulation compiled for the browser.
- `tools/scorecard.py`: runs several planets and prints one table of how they fared.
- `tools/build_artifact.py`: packs a recording and the viewer into a folder that runs from any web page.
