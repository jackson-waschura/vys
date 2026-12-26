"""Draw a planet as a flat map: relief shading, rivers, ore, plate borders.

    .venv/bin/python tools/render_planet.py 1 2 3 --n 96 --out /tmp/planets [--view map|geo|both] [--set tilt=40]
"""
import argparse
import os
import time

import numpy as np
from PIL import Image, ImageDraw

ORE_RGB = np.array([[150, 150, 150], [196, 164, 122], [35, 35, 40], [40, 160, 110], [165, 50, 40], [255, 205, 40],
                    [250, 250, 250], [120, 60, 190], [40, 110, 210], [255, 120, 20], [255, 60, 170], [120, 30, 20]])
SEA = [(-9000, (14, 30, 62)), (-4500, (22, 48, 88)), (-2500, (34, 72, 118)), (-600, (62, 112, 152)),
       (-150, (104, 158, 178)), (0, (150, 192, 192))]
LAND = [(0, (150, 163, 116)), (200, (166, 174, 124)), (600, (196, 184, 138)), (1300, (184, 158, 118)),
        (2400, (150, 124, 102)), (3800, (172, 160, 154)), (5500, (240, 240, 242)), (12000, (255, 255, 255))]


def ramp(x, stops):
    xs = [s[0] for s in stops]
    return np.stack([np.interp(x, xs, [s[1][k] for s in stops]) for k in range(3)], -1)


def sampler(g, n, width):
    """Pixel -> cells and weights (cell plus its four neighbours, smooth falloff)."""
    from kindling.core.grid import locate
    hgt = width // 2
    lon = (np.arange(width) + .5) / width * 2 * np.pi - np.pi
    lat = np.pi / 2 - (np.arange(hgt) + .5) / hgt * np.pi
    lon, lat = np.meshgrid(lon, lat)
    d = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    c = locate(d, n)
    ring = np.concatenate([c[..., None], g.nbr[c], g.nbr[g.nbr[c]].reshape(*c.shape, 16)], -1)
    ring = np.sort(ring, -1)
    dup = np.concatenate([np.zeros_like(ring[..., :1], bool), ring[..., 1:] == ring[..., :-1]], -1)
    d2 = ((g.xyz[ring] - d[..., None, :]) ** 2).sum(-1) / (1.5708 / n) ** 2
    w = np.exp(-d2 * 2.4) * ~dup
    return c, ring, w / w.sum(-1, keepdims=True)


def draw(land, causes, g, n, width=1600, view="map", hab=range(12)):
    c, ring, wt = sampler(g, n, width)
    h = (land["height"][ring] * wt).sum(-1)
    R = 9.8 / float(causes.gravity)
    img = np.where((h < 0)[..., None], ramp(h / R, SEA), ramp(h / R, LAND))
    if view == "geo":
        img = np.where((h < 0)[..., None], (70, 84, 100), (212, 208, 198)) * 1.0
        soil = (land["soil"][ring] * wt).sum(-1)[..., None]
        img = np.where((h < 0)[..., None], img, img * (1 - .35 * soil) + np.array([90, 130, 60]) * .35 * soil)
    px_km = 2 * np.pi * 300 / width
    coslat = np.cos(np.pi / 2 - (np.arange(width // 2) + .5) / (width // 2) * np.pi)[:, None].clip(.15)
    hs = np.where(h < 0, h * .35, h) / R
    dx = (np.roll(hs, -1, 1) - np.roll(hs, 1, 1)) / (2 * px_km * coslat)
    dy = np.gradient(hs, axis=0) / px_km
    k = 1 / 130.0
    shade = (1 + (dx + dy) * k * .9) / np.sqrt(1 + (dx * k) ** 2 + (dy * k) ** 2)
    img = img * np.clip(.35 + .65 * shade, .3, 1.45)[..., None]
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    dr = ImageDraw.Draw(im, "RGBA")
    xy = np.stack([(g.lon + np.pi) / (2 * np.pi) * width, (np.pi / 2 - g.lat) / np.pi * width / 2], 1)
    if view == "geo":
        edge = (land["plate"][c] != land["plate"][np.roll(c, 1, 1)]) | (land["plate"][c] != land["plate"][np.roll(c, 1, 0)])
        a = np.asarray(im).copy(); a[edge] = (a[edge] * .3 + np.array([200, 40, 30]) * .7); im = Image.fromarray(a)
        dr = ImageDraw.Draw(im, "RGBA")
    down, up = land["down"], land["area_up"]
    # Rivers step between square cells; ease each line toward its neighbours along the stream before drawing.
    order = np.argsort(up)
    main = np.arange(len(down)); main[down[order]] = order      # largest tributary, written last
    pos, live = g.xyz.copy(), (up > 300) & (down != np.arange(len(down)))
    for _ in range(3):
        pos = np.where(live[:, None], .4 * pos + .3 * pos[down] + .3 * pos[main], pos)
    pos /= np.linalg.norm(pos, axis=1, keepdims=True)
    xy = np.stack([(np.arctan2(pos[:, 1], pos[:, 0]) + np.pi) / (2 * np.pi) * width,
                   (.5 - np.arcsin(pos[:, 2].clip(-1, 1)) / np.pi) * width / 2], 1)
    for i in np.argsort(up):
        j = down[i]
        if up[i] < 500 or j == i or land["height"][i] < 0:
            continue
        if abs(xy[i, 0] - xy[j, 0]) < width / 3:
            s = np.log10(up[i] / 500)
            dr.line([*xy[i], *xy[j]], fill=(38, 88, 140, int(min(255, 110 + 120 * s))), width=1 + int(1.6 * s))
    if view == "geo":
        ore = land["ore"] / g.area[:, None]
        r0 = max(2.0, width / n / 14)
        for m in range(12):
            k = int(hab[m])          # colour by where it forms; bedrock and clay are left out, they are everywhere
            if k < 2:
                continue
            top = np.quantile(ore[ore[:, m] > 0, m], .9) if (ore[:, m] > 0).any() else 1
            for i in np.nonzero(ore[:, m] > .12 * top)[0]:
                r = r0 * min(1.6, .6 + ore[i, m] / top)
                x, y = xy[i] + 2.2 * np.array([np.cos(k * .63), np.sin(k * .63)])
                dr.ellipse([x - r, y - r, x + r, y + r], fill=(*map(int, ORE_RGB[k]), 235))
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seeds", type=int, nargs="+")
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--out", default="planets")
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--view", default="map", choices=["map", "geo", "both"])
    ap.add_argument("--set", nargs="*", default=[], help="cause=value")
    ap.add_argument("--sheet", action="store_true", help="also tile all maps into sheet.png")
    a = ap.parse_args()
    import dataclasses
    import jax
    from kindling import planet
    from kindling.core.config import Cfg
    from kindling.core.grid import make_grid
    from kindling.core.state import empty_world
    os.makedirs(a.out, exist_ok=True)
    cfg, g = Cfg(n_face=a.n, max_people=8, max_sites=2, max_designs=2), make_grid(a.n)
    over = {k: float(v) for k, v in (s.split("=") for s in a.set)}
    sheet = []
    for seed in a.seeds:
        t = time.time()
        causes = planet.causes_from_seed(seed, **over)
        w = planet.init(empty_world(cfg, planet.planet_key(seed)).replace(causes=causes), cfg, g)
        land = {f.name: np.asarray(getattr(w.land, f.name)) for f in dataclasses.fields(w.land)}
        land["area_up"] = np.asarray(planet.accumulate(w.land.down, g.area))
        t = time.time() - t
        s = jax.device_get(planet.summarize(w.causes, w.land, g))
        hab = np.asarray(planet.mineral_habits(w))
        print(f"seed {seed} {t:.1f}s", planet.describe(causes, s, hab))
        print("   ", [planet.HABIT_NAMES[i] for i in hab])
        print("   ", {f.name: round(float(getattr(causes, f.name)), 2) for f in dataclasses.fields(causes)})
        print("   ", {k: np.round(v, 2).tolist() for k, v in (s or {}).items()})
        for v in (["map", "geo"] if a.view == "both" else [a.view]):
            im = draw(land, causes, g, a.n, a.width, v, hab)
            im.save(f"{a.out}/planet_{seed}_{v}.png")
            sheet.append(im)
    if a.sheet:
        cols = 2 if len(sheet) > 1 else 1
        W, H = sheet[0].size
        big = Image.new("RGB", (W * cols, H * ((len(sheet) + cols - 1) // cols)))
        for i, im in enumerate(sheet):
            big.paste(im, (i % cols * W, i // cols * H))
        big.save(f"{a.out}/sheet.png")


if __name__ == "__main__":
    main()
