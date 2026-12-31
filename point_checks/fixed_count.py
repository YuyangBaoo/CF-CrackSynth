"""Exactly K checks. One native pixel per interlaced stratum.

Predict each pixel with replies outside its own stratum. A common affinity pass
produces both the stratum-deleted map and the unrestricted diagnostic. Only the
former has a design-unbiased same-draw audit under this sampling design.
"""

from dataclasses import dataclass

import numpy as np
import torch

from . import prediction
from .audit import coefficient, held_area, probability
from .network import GRID, distances, look, pool, signs
from .proposal import Locations, areas, cell_ids, generator
from .proposal import probability as proposal


@dataclass
class Fixed:
    stratum: np.ndarray
    mass: np.ndarray
    choices: np.ndarray
    counts: np.ndarray

    def sample(self, key):
        """One cell in each stratum with probability proportional to native mass."""
        rng = generator(key, "within-stratum")
        idx = self.choices
        w = (self.counts * self.mass).ravel()[idx] * (idx >= 0)
        f = w.cumsum(1)
        np.testing.assert_allclose(f[:, -1], 1.0, rtol=1e-12)
        f /= f[:, -1:]
        ix = (rng.random((len(idx), 1)) >= f).sum(1)
        chosen = idx[np.arange(len(idx)), ix]
        if np.any(chosen < 0):
            raise ValueError("Selected an empty cell")
        return chosen, self.mass.ravel()[chosen]

    def locations(self, shape, key):
        cells, prob = self.sample(key)
        xy = []
        rng = generator(key, "within-cell")
        for c, n in zip(divmod(cells, GRID), shape, strict=True):
            ix = (2 * np.arange(n) + 1) * GRID // (2 * n)
            b = ix.searchsorted(c)
            e = ix.searchsorted(c + 1)
            xy.append(rng.integers(b, e))
        pixel = xy[0] * shape[1] + xy[1]
        np.testing.assert_array_equal(cell_ids(shape, pixel), cells)
        assert len(np.unique(pixel)) == len(cells)
        return Locations(shape, pixel, cells, prob, np.zeros(len(cells), dtype=np.float64))


def construct(logits, count, k, key):
    """Spread adjacent ranks across different groups. Group before drawing any labels.

    Absolute group numbers are arbitrary. The sampling order also indexes the reply
    to remove from each query. Permit cells with zero area but never select them.
    """
    count = np.asarray(count, np.int64)
    if not 2 <= k < np.count_nonzero(count):
        raise ValueError("Need at least K+1 occupied cells")
    q = proposal(logits, count, k)
    weight = (q * count).ravel()
    j = np.flatnonzero(weight)
    order = generator(key, "rank-ties").permutation(j)
    rank = order[np.argsort(-weight[order], kind="stable")]
    nb = (len(rank) + k - 1) // k
    a = np.full(nb * k, -1, np.int64)
    a[: len(rank)] = rank
    a = a.reshape(nb, k)
    a[1::2] = a[1::2, ::-1].copy()
    choices = a.T.copy()
    grouped = np.full(len(weight), -1, dtype=np.int64)
    group = np.broadcast_to(np.arange(k)[:, None], choices.shape)
    valid = choices >= 0
    grouped[choices[valid]] = group[valid]
    sums = np.bincount(grouped[j], weights=weight[j], minlength=k)
    per = q.ravel().copy()
    per[j] /= sums[grouped[j]]
    if not np.all((per[j] > 0) & (per[j] <= 1)):
        raise ValueError("Invalid selection probabilities")
    assert np.array_equal(grouped >= 0, count.ravel() > 0)
    return Fixed(grouped.reshape(count.shape), per.reshape(count.shape), choices, count)


def plan(shape, logits, k, key):
    design = construct(logits, areas(shape), k, key)
    return design.stratum, design.locations(shape, key)


@torch.inference_mode()
def predict(net, f, sites, replies, groups, twofold=False):
    """Matched maps from identical point lists. An optional two-fold map uses half."""
    data = prediction.pack(sites, replies, f.device)
    group = torch.as_tensor(np.stack(groups), device=f.device)
    grid = torch.arange(GRID * GRID, device=f.device)[None].expand(len(f), -1)
    where = group.flatten(1)
    key = look(f, data.cell)
    if not (
        data.valid.all()
        and (
            where.gather(1, data.cell) == torch.arange(data.cell.size(1), device=f.device)
        ).all()
    ):
        raise ValueError("Expected exactly one reply per stratum, in order")
    labels = signs(data.y)
    width = max(32, min(16384, 800000 // data.cell.numel()))
    masked, full, half = [], [], []
    for index in grid.split(width, dim=1):
        q = look(f, index)
        W = net.weights(q, key, distances(index, data.cell), data.valid)
        full.append(net.final(q, pool(W, labels)))
        remove = where.gather(1, index)
        label_ids = torch.arange(data.cell.size(1), device=f.device)
        other = remove[:, :, None] != label_ids
        if twofold:
            selected = (remove[:, :, None] % 2) != (label_ids % 2)
            half.append(net.final(q, pool(W * selected[..., None], labels)))
        masked.append(net.final(q, pool(W * other[..., None], labels)))
    series = [("stratum", masked), ("unrestricted", full)]
    if twofold:
        series.append(("twofold", half))
    return {k: prediction.stored(torch.cat(v, 1).reshape(-1, GRID, GRID)) for k, v in series}


def audit(valid, base, code, site, y, withdrawn=None):
    """Report a signed total. No second-moment claim for a one-per-stratum draw."""
    left = held_area(valid, site.cell)
    weight = (1.0 - site.pi) / site.pi
    m = probability(code)
    result = {}
    for key in ("miss", "gain"):
        a = coefficient(code, base, key)
        plug = np.sum(a * m * left, dtype=np.float64)
        marker = a if withdrawn is None else coefficient(withdrawn, base, key)
        aux = m if withdrawn is None else probability(withdrawn)
        accepted = marker.ravel()[site.cell]
        observed = aux.ravel()[site.cell]
        result[key + "_estimate"] = float(plug + weight @ (accepted * (y - observed)))
        result[key + "_direct"] = float(weight @ (accepted * y))
        result[key + "_plugin"] = float(plug)
    return result
