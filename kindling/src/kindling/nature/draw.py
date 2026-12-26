"""Flat maps of any field to PNG, for looking at the climate while tuning it.
    python -m kindling.nature.draw out.png [tier] [seed] [cause=value ...]"""
import sys
import numpy as np
from ..core.grid import locate, make_grid

RAMPS = {"temp": [(0, (60, 40, 110)), (.3, (120, 150, 210)), (.5, (235, 235, 225)), (.75, (230, 160, 80)), (1, (140, 30, 30))],
         "wet": [(0, (232, 205, 150)), (.25, (215, 215, 150)), (.5, (110, 175, 130)), (1, (20, 60, 120))],
         "green": [(0, (225, 205, 160)), (.5, (130, 165, 90)), (1, (25, 75, 45))],
         "heat": [(0, (245, 240, 230)), (.5, (225, 140, 70)), (1, (90, 20, 40))],
         "white": [(0, (110, 105, 95)), (1, (255, 255, 255))]}


def image(x, n, lo, hi, ramp, height=None, width=480):
    lon, lat = np.meshgrid((np.arange(width) + .5) / width * 2 * np.pi - np.pi, np.pi / 2 - (np.arange(width // 2) + .5) / (width // 2) * np.pi)
    c = locate(np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1).reshape(-1, 3), n)
    v = np.clip((np.asarray(x, np.float64) - lo) / (hi - lo), 0, 1)
    p, col = zip(*RAMPS[ramp])
    rgb = np.stack([np.interp(v, p, [q[i] for q in col]) for i in range(3)], -1)[c]
    if height is not None:
        h = np.asarray(height)
        g = make_grid(n)
        shade = np.tanh((np.maximum(h, 0) - np.maximum(h, 0)[g.nbr[:, 1]]) / 500) * 28
        land = h > 0
        coast = land & (h[g.nbr] <= 0).any(1)
        rgb = rgb + (shade * land)[c][:, None]
        rgb = np.where(coast[c][:, None], rgb * .55, rgb)
    return np.clip(rgb, 0, 255).astype(np.uint8).reshape(width // 2, width, 3)


def sheet(path, panels, cols=3):
    """panels: [(caption, uint8 image)]."""
    from PIL import Image, ImageDraw
    h, w = panels[0][1].shape[:2]
    rows = -(-len(panels) // cols)
    out = Image.new("RGB", (cols * (w + 8), rows * (h + 26)), (250, 248, 242))
    d = ImageDraw.Draw(out)
    for i, (t, im) in enumerate(panels):
        x, y = (i % cols) * (w + 8) + 4, (i // cols) * (h + 26)
        d.text((x + 2, y + 6), t, fill=(40, 40, 40))
        out.paste(Image.fromarray(im), (x, y + 22))
    out.save(path)


def main(path, tier="small", seed="1", *causes):
    import jax
    import jax.numpy as jnp
    from ..core import events
    from ..core.config import TIERS
    from . import init, step
    from .testworld import rough_planet
    cfg = TIERS[tier]
    n = cfg.n_face
    g = make_grid(n)
    w = rough_planet(cfg, int(seed), **{**dict(water=.65), **{k: float(v) for k, v in (a.split("=") for a in causes)}})
    w = jax.jit(init, static_argnums=1)(w, cfg, g)
    year = max(4, round(52 * float(w.causes.year_scale)))

    @jax.jit
    def quarter(w):
        def one(w, _):
            w = step(w.replace(ev=events.clear(w.ev)), cfg, g, jax.random.fold_in(w.key, w.step))
            return w.replace(step=w.step + 1), (w.sky.temp, w.sky.rain, w.water.moist, w.sky.wind)
        w, y = jax.lax.scan(one, w, None, length=year // 4)
        return w, jax.tree.map(lambda x: x.mean(0), y)
    q = []
    for _ in range(4):
        w, y = quarter(w)
        q.append(jax.tree.map(np.asarray, (y, w.sky.snow, w.sky.ice)))
    h = np.asarray(w.land.height)
    land = h > 0
    T = [a[0][0] for a in q]
    draw = lambda x, lo, hi, r: image(np.where(land, x, np.nan_to_num(x)), n, lo, hi, r, h)
    white = lambda s: np.where(land, np.clip(s[1] / 60, 0, 1), s[2])
    year_rain = np.mean([a[0][1] for a in q], 0) * 52
    sheet(path, [
        ("height m, 0..4000", image(np.where(land, h, -2000), n, -2000, 4000, "heat", h)),
        ("year mean temperature -40..40 C", draw(np.mean(T, 0), -40, 40, "temp")),
        ("rain 0..2500 mm a (calendar) year", draw(year_rain, 0, 2500, "wet")),
        ("temperature, first quarter (north spring/summer)", draw(T[0], -40, 40, "temp")),
        ("temperature, third quarter", draw(T[2], -40, 40, "temp")),
        ("snow and ice end of first quarter", draw(white(q[0]), 0, 1, "white")),
        ("rain, first quarter 0..60 mm/week", draw(q[0][0][1], 0, 60, "wet")),
        ("rain, third quarter 0..60 mm/week", draw(q[2][0][1], 0, 60, "wet")),
        ("snow and ice end of third quarter", draw(white(q[2]), 0, 1, "white")),
        ("forest", image(np.where(land, w.life.forest, 0), n, 0, 1, "green", h)),
        ("river flow, log 0.3..1000 m3/s", image(np.log10(np.maximum(w.water.flow, .3)), n, -.5, 3, "wet", h)),
        ("mean wind 0..16 m/s", draw(np.mean([a[0][3] for a in q], 0), 0, 16, "heat")),
        ("game", image(w.life.game, n, 0, 1, "green", h)),
        ("fault strain", image(w.land.stress, n, 0, 1, "heat", h)),
        ("uv 0..1", image(w.sky.uv, n, 0, 1, "heat", h))])


if __name__ == "__main__":
    main(*sys.argv[1:])
