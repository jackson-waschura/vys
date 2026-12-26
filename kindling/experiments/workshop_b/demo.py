import sys, time
import jax, jax.numpy as jnp, numpy as np
from .examples import examples
from .physics import evaluate_full
from .testmats import mats, causes
from kindling.core.names import EFFECTS
np.set_printoptions(precision=3, suppress=True, linewidth=170)
ex = examples()
names = [n for n in ex if len(sys.argv) < 2 or sys.argv[1] in n]
D = jax.tree.map(lambda *x: jnp.stack(x), *[ex[n] for n in names])
t = time.time()
P, L = jax.jit(jax.vmap(lambda d: evaluate_full(d, mats(), causes())))(D)
P, L = jax.tree.map(np.asarray, (P, L))
print("compile+run", round(time.time() - t, 1))
for i, n in enumerate(names):
    b = int(np.argmax(L.useful[i].sum(-1)))
    eff = {e: round(float(P.effect[i, b, k]), 4) for k, e in enumerate(EFFECTS) if P.effect[i, b, k] > 1e-4}
    print(f"{n:28s} ok={int(P.ok[i])} probe{b} in: stream {L.water_wind[i,b]:.0f} crew {L.crew[i,b]:.0f} steam {L.steam[i,b]:.1f} "
          f"pumped {L.pumped[i,b]:.0f} W | fire {L.fire[i,b]/1e3:.1f}kW steam {L.to_steam[i,b]/1e3:.2f}kW | T {P.temp[i,b]:.0f} fuel {P.fuel[i,b]:.0f}"
          f" life {P.life[i]:.0f} burst {P.burst[i]:.2f} strain {L.strain[i].max():.2f} pmax {L.pressure[i].max()/1e3:.1f}kPa umax {L.speed[i,...,b].max():.2f} uns {L.unsettled[i].max():.3f}\n      {eff}")
    if len(names) == 1:
        print("useful by probe\n", L.useful[i]); print("crew", L.crew[i], "stream", L.water_wind[i], "lost", L.lost[i])
