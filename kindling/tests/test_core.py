import jax, jax.numpy as jnp, numpy as np
from kindling.core import config, det, events, grid, know, state


def test_grid():
    n = 16
    g = grid.make_grid(n)
    nb = np.asarray(g.nbr)
    assert (grid.locate(np.asarray(g.xyz), n) == np.arange(6 * n * n)).all()
    for c in range(len(nb)):
        assert len(set(nb[c])) == 4 and c not in nb[c]
        for d in nb[c]:
            assert c in nb[d]
    assert abs(float(g.area.sum()) - 4 * np.pi * 300**2) < 100


def test_world_and_events():
    cfg = config.TIERS["test"]
    w = state.empty_world(cfg, jax.random.key(0))
    ev = jax.jit(lambda e: events.emit(e, 3, jnp.arange(20), 1, -1, jnp.arange(20.), jnp.arange(20) % 2 == 0))(w.ev)
    assert int(ev.n) == 10 and int(ev.cell[0]) == 18
    ev = events.emit(ev, 4, jnp.arange(20), 1, -1, 1.0, jnp.ones(20, bool))
    assert int(ev.n) == 16


def test_det_know():
    x = jnp.array([.5, .25, 1.]); s = jnp.array([0, 0, -1])
    assert np.allclose(det.segsum(x, s, 2), [.75, 0])
    k = know.bit(jnp.array([33, -1]), 16)
    assert know.has(k, jnp.array([33, 33])).tolist() == [True, False]
    assert know.unpack(k, 64)[0].sum() == 1
