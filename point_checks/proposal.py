"""Label-free probability sampling and native-to-map indexing."""

import hashlib
from dataclasses import dataclass

import numpy as np

GRID = 256


def cell_ids(shape, where=None):
    """Centre of a native reference pixel on the fixed map grid."""
    h, w = map(int, shape)
    row = lambda x, n: ((2 * x + 1) * GRID) // (2 * n)
    if where is not None:
        y, x = np.divmod(np.asarray(where, dtype=np.int64), w)
        return row(y, h) * GRID + row(x, w)
    return row(np.arange(h), h)[:, None] * GRID + row(np.arange(w), w)[None, :]


def areas(shape):
    """Number of native reference pixels represented by each grid site."""
    h, w = map(int, shape)

    def counts(n):
        return np.bincount(((2 * np.arange(n) + 1) * GRID) // (2 * n), minlength=GRID)

    return np.multiply.outer(counts(h), counts(w))


def tile_sum(values, cell):
    return np.bincount(cell.ravel(), weights=values.ravel(), minlength=GRID**2).reshape(
        GRID, GRID
    )


def probability(logits, count, n, rule="both"):
    """Assign an inclusion probability to each native site, constant within a cell.
    Inputs are detector logits and the number of eligible sites per cell.
    """
    assert logits.shape == (5, GRID, GRID) and count.shape == (GRID, GRID)
    assert np.isfinite(logits).all() and (count >= 0).all() and 0 < n < 0.8 * count.sum()
    probs = 1.0 / (1.0 + np.exp(-0.5 * logits.astype(np.float64)))
    spread = probs.std(axis=0)
    within = np.sqrt((probs * (1.0 - probs)).mean(axis=0))
    flat = np.ones_like(within) / count.sum()

    def unit(x):
        den = (x * count).sum()
        return x / den if den > 0 else flat

    if rule == "both":
        q = 0.2 * flat + 0.4 * (unit(within) + unit(spread))
    elif rule == "uniform":
        q = flat
    elif rule == "within":
        q = 0.2 * flat + 0.8 * unit(within)
    elif rule == "spread":
        q = 0.2 * flat + 0.8 * unit(spread)
    else:
        raise ValueError(rule)
    q = np.where(count > 0, q * n, 0.0)
    if q.max() > 0.8:

        def mass(scale):
            return (np.minimum(0.8, q * scale) * count).sum()

        low, high = 1.0, 2.0
        while mass(high) < n:
            high *= 2.0
        for _ in range(60):
            mid = (low + high) / 2.0
            if mass(mid) < n:
                low = mid
            else:
                high = mid
        q = np.minimum(0.8, high * q)
    assert np.all((q[count > 0] > 0) & (q[count > 0] <= 0.8))
    np.testing.assert_allclose((q * count).sum(), n, rtol=1.0e-11)
    return q


def generator(key, stream):
    raw = hashlib.sha256((str(key) + "|" + str(stream)).encode("utf-8")).digest()[:16]
    return np.random.Generator(np.random.PCG64(int.from_bytes(raw, "big")))


@dataclass
class Locations:
    shape: tuple
    pixel: np.ndarray
    cell: np.ndarray
    pi: np.ndarray
    split: np.ndarray


def choose(shape, q, key):
    """Independent Bernoulli sampling in raster order, before any reference is read."""
    h, w = map(int, shape)
    rng = generator(key, "locations")
    cx = ((2 * np.arange(w) + 1) * GRID) // (2 * w)
    out = []
    for i in range(0, h, 128):
        cy = ((2 * np.arange(i, min(h, i + 128)) + 1) * GRID) // (2 * h)
        pr = q[cy[:, None], cx[None, :]]
        out.append(np.flatnonzero(rng.random(pr.shape) < pr) + i * w)
    pixel = np.concatenate(out)
    idx = cell_ids(shape, pixel)
    split = generator(key, "partition").random(len(pixel))
    return Locations(tuple(shape), pixel, idx, q.ravel()[idx], split)
