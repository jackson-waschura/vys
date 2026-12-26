import functools
import jax, jax.numpy as jnp, numpy as np, pytest
from kindling import world
from kindling.core.config import TIERS

CFG = TIERS["test"]


@functools.lru_cache
def born(seed=4):
    return world.create(CFG, seed)


def same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y), equal_nan=False)
               for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True))


def test_begins_with_people():
    w = born()
    assert int(world.founders(w).sum()) >= 1 and int(w.ppl.alive.sum()) > 10
    assert int(w.sites.pop.sum()) == int(w.ppl.alive.sum())


def test_replays_exactly_and_stays_finite():
    w = born()
    a, ev = world.run(w, CFG, 26)
    b, _ = world.run(world.run(w, CFG, 13)[0], CFG, 13)      # split differently, same history
    assert int(a.step) == int(w.step) + 26 and same(a, b)
    for x in jax.tree.leaves(a):
        if jnp.issubdtype(x.dtype, jnp.floating):
            assert bool(jnp.isfinite(x).all())
    assert ev.kind.shape[0] == 26


def test_keeps_shapes_and_types():
    w = born()
    out = jax.eval_shape(lambda w: world.step(w, CFG), w)
    a = [(x.shape, x.dtype) for x in jax.tree.leaves(w)]
    assert a == [(x.shape, x.dtype) for x in jax.tree.leaves(out)]
    assert jax.tree.structure(w) == jax.tree.structure(out)
