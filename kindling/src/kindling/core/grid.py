"""Cube-sphere grid. Cell index c = face * N * N + j * N + i. Built once in numpy, cached."""
import functools
import jax.numpy as jnp
import numpy as np
from .config import RADIUS_KM
from .struct import struct

# face -> (centre, u axis, v axis); right-handed, u = +i, v = +j
FACES = np.array([
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
    [[0, 1, 0], [-1, 0, 0], [0, 0, 1]],
    [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
    [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    [[0, 0, -1], [0, 1, 0], [1, 0, 0]]], dtype=np.float64)


@struct
class Grid:
    xyz: jnp.ndarray     # [C,3] unit vectors; z is the spin axis
    lat: jnp.ndarray     # [C] radians
    lon: jnp.ndarray     # [C] radians
    area: jnp.ndarray    # [C] km2
    nbr: jnp.ndarray     # [C,4] int32: +i, -i, +j, -j. Symmetric: a in nbr[b] <=> b in nbr[a]
    dist: jnp.ndarray    # [C,4] km to each neighbour


def dirs(face, a, b):
    """Unit vectors for equiangular face coordinates a, b in [-1, 1]."""
    ta, tb = np.tan(np.asarray(a) * np.pi / 4), np.tan(np.asarray(b) * np.pi / 4)
    F = FACES[np.asarray(face)]
    p = F[..., 0, :] + F[..., 1, :] * ta[..., None] + F[..., 2, :] * tb[..., None]
    return p / np.linalg.norm(p, axis=-1, keepdims=True)


def locate(xyz, n):
    """Cell index containing each unit vector (numpy). Inverse of `dirs` at cell centres."""
    xyz = np.asarray(xyz, dtype=np.float64)
    f = np.argmax(xyz @ FACES[:, 0].T, axis=-1)
    F = FACES[f]
    c = np.einsum("...k,...k", xyz, F[..., 0, :])
    a = np.arctan(np.einsum("...k,...k", xyz, F[..., 1, :]) / c) * 4 / np.pi
    b = np.arctan(np.einsum("...k,...k", xyz, F[..., 2, :]) / c) * 4 / np.pi
    i = np.clip(((a + 1) * n / 2).astype(int), 0, n - 1)
    j = np.clip(((b + 1) * n / 2).astype(int), 0, n - 1)
    return f * n * n + j * n + i


@functools.lru_cache(maxsize=8)
def make_grid(n: int) -> Grid:
    f, j, i = np.meshgrid(np.arange(6), np.arange(n), np.arange(n), indexing="ij")
    f, j, i = f.ravel(), j.ravel(), i.ravel()
    s = 2.0 / n
    a, b = -1 + (i + .5) * s, -1 + (j + .5) * s
    xyz = dirs(f, a, b)
    nbr = np.stack([locate(dirs(f, a + da * s, b + db * s), n)
                    for da, db in [(1, 0), (-1, 0), (0, 1), (0, -1)]], 1)
    corner = [dirs(f, a + x * s / 2, b + y * s / 2) for x, y in [(-1, -1), (1, -1), (1, 1), (-1, 1)]]
    quad = np.linalg.norm(np.cross(corner[2] - corner[0], corner[3] - corner[1]), axis=1) / 2
    area = quad / quad.sum() * 4 * np.pi * RADIUS_KM ** 2
    dist = np.arccos(np.clip(np.einsum("ck,cdk->cd", xyz, xyz[nbr]), -1, 1)) * RADIUS_KM
    f32 = lambda x: np.asarray(x, np.float32)
    # Kept as numpy so a cached grid never holds a tracer; jit turns them into constants or inputs.
    return Grid(f32(xyz), f32(np.arcsin(xyz[:, 2])), f32(np.arctan2(xyz[:, 1], xyz[:, 0])),
                f32(area), nbr.astype(np.int32), f32(dist))
