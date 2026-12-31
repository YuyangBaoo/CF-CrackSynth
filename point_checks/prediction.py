"""Mapping, leave-one and leave-two audit from a sparse reply list.

No argument to this module contains a full field reference. Functions act on a
batch. Reserve memory for up to one working block of query-to-check affinities.
"""

from dataclasses import dataclass

import numpy as np
import torch

from .audit import held_area, quantize, report
from .network import GRID, distances, features, look, pool, signs
from .proposal import areas


@dataclass
class Readings:
    cell: torch.Tensor
    y: torch.Tensor
    part: torch.Tensor

    @property
    def valid(self):
        return self.cell >= 0


def pack(locations, labels, device):
    n = len(locations)
    size = max(1, max(len(a.cell) for a in locations))
    cells = np.full((n, size), -1, dtype=np.int64)
    values = np.zeros((n, size), dtype=np.float32)
    split = np.ones((n, size), dtype=np.float64)
    if len(labels) != n:
        raise ValueError("Missing images")
    for i, (site, reply) in enumerate(zip(locations, labels)):
        m = len(site.cell)
        if m != len(reply) or not np.isin(reply, [0, 1]).all():
            raise ValueError("Expected one response per location")
        cells[i, :m] = site.cell
        values[i, :m] = reply
        split[i, :m] = site.split
    return Readings(*[torch.as_tensor(v, device=device) for v in (cells, values, split)])


def prepare_features(rgb, logits, device):
    x = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float() / 255.0
    z = torch.as_tensor(logits, device=device).float()
    return features(x, z)


def channels(reads, fractions):
    labels = signs(reads.y)
    out = {"shared": labels}
    for key, fraction in fractions.items():
        out[key] = labels * (reads.part[..., None] < fraction)
    return out


def stored(x):
    return quantize(x.cpu().numpy())


@torch.inference_mode()
def map_logits(net, f, reads, values=None, queries=None, max_edges=800000, precise=False):
    """All requested maps with a common spatial pass. Keys in values name methods."""
    if values is None:
        values = {"shared": signs(reads.y)}
    if queries is None:
        queries = torch.arange(GRID * GRID, device=f.device)[None].expand(len(f), -1)
    key = look(f, reads.cell)
    values_all = torch.cat(list(values.values()), -1)
    parts = []
    width = max(16, min(16384, max_edges // reads.cell.numel()))
    for index in queries.split(width, dim=1):
        x = look(f, index)
        d = distances(index, reads.cell)
        w = net.weights(x, key, d, reads.valid)
        fields = pool(w, values_all, precise)
        parts.append(torch.stack([net.final(x, v) for v in fields.split(2, -1)], 1))
    raw = torch.cat(parts, 2)
    return dict(zip(values, raw.unbind(1)))


@torch.inference_mode()
def inspect(net, f, reads, fractions, folds=5):
    """Additional costs of deletion involve only the checked sites."""
    idx = reads.cell
    x = look(f, idx)
    d = distances(idx, idx)
    one, both = net.deletions(x, reads.y, d, reads.valid)
    scores = {"shared": one}
    W = net.weights(x, x, d, reads.valid)
    labels = signs(reads.y)
    if folds > 1:
        h = (reads.part * folds).long()
        W2 = W * (h[:, :, None] != h[:, None, :])[..., None]
        scores["fold"] = net.final(x, pool(W2, labels, True))
    for key, fraction in fractions.items():
        values = labels * (reads.part[..., None] < fraction)
        scores[key] = net.final(x, pool(W, values, True))
    return {k: stored(v) for k, v in scores.items()}, stored(both)


@torch.inference_mode()
def survey(net, f, prior, sites, labels, fractions=None, counts=None, extras=None):
    """Return quantized maps and per-image estimates computed only from checks."""
    if fractions is None:
        fractions = {"half": 0.5, "most": 0.8}
    reads = pack(sites, labels, f.device)
    values = channels(reads, fractions)
    if extras is not None:
        values.update(extras)
    maps = {
        k: stored(v.reshape(-1, GRID, GRID))
        for k, v in map_logits(net, f, reads, values).items()
    }
    checked, pair = inspect(net, f, reads, fractions)
    records = []
    for j, (loc, truth) in enumerate(zip(sites, labels)):
        n = len(loc.cell)
        valid = counts[j] if counts is not None else areas(loc.shape)
        hidden = held_area(valid, loc.cell)
        info = {"checks": n, "hits": int(np.sum(truth)), "sites": int(valid.sum())}
        info["shared"] = report(
            hidden,
            prior[j],
            maps["shared"][j],
            loc,
            truth,
            checked["shared"][j, :n],
            pair[j, :n, :n],
            cross=checked["fold"][j, :n],
        )
        for key, fraction in fractions.items():
            info[key] = report(
                hidden,
                prior[j],
                maps[key][j],
                loc,
                truth,
                checked[key][j, :n],
                fraction=fraction,
            )
        records.append(info)
    return maps, records
