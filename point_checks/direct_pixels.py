"""Direct pixel audit of the two primary contrasts on the sealed maps.

This second implementation enumerates each native reference pixel. No tile
totals, compressed replay ranges or precomputed metric summaries enter the
verification. The archive readers, design weights and block digests are shared.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import checks
from .design import PRIMARY, resampling
from .evaluation import map_block
from .files import array_digest, read, save
from .observations import Paths
from .panels import Archive

NAMES = ("shared", "profile_unet", "half")


def expand(shape):
    h, w = shape
    rows = np.floor(256 * (np.arange(h) + 0.5) / h).astype(np.int32)
    cols = np.floor(256 * (np.arange(w) + 0.5) / w).astype(np.int32)
    return (256 * rows[:, None] + cols).ravel()


def exact_crossing(bins, weights):
    """Find each last admissible tied block by binary lifting on native counts."""
    h = torch.as_tensor(bins, device="cuda", dtype=torch.int64).cumsum(2)
    b = torch.as_tensor(weights, dtype=torch.int64, device="cuda")
    total = (h[:, :, -1][None] * b[:, :, None]).sum(1)
    n = total[:, 1]
    c = h.permute(1, 2, 0).contiguous()

    def read_at(k, which):
        valid = (k >= 0) & (k < 65536)
        t = (c[which, k.clamp(0, 65535)] * b).sum(1)
        return torch.where(valid, t, 0)

    j = torch.full_like(n, -1)
    for power in reversed(range(16)):
        k = j + (1 << power)
        use = (k < 65536) & (100 * read_at(k, 1) <= n)
        j = torch.where(use, k, j)
    p = read_at(j, 0)
    q = read_at(j, 1)
    hit = read_at(j + 1, 0) - p
    gap = read_at(j + 1, 1) - q
    assert torch.all((gap > 0) & (total[:, 0] > 0) & (n > 0)).item()
    return ((p + (n - 100 * q).double() / gap / 100 * hit) / total[:, 0]).cpu().numpy()


def evaluate(paths, k, draws, seeds):
    paths.seal()
    rows = paths.eligible(k)
    root = paths.source / k
    dest = paths.run / "independent_replay" / k
    dest.mkdir(exist_ok=True, parents=True)
    tic = time.monotonic()
    lot = np.array([r["lot"] for r in rows])
    g = int(lot.max()) + 1
    m = len(rows)
    groups = np.eye(g, dtype=np.int8)[lot].T
    weights = np.vstack([np.ones(g, dtype=int), resampling(k, g)])
    area = np.asarray([r["w"] * r["h"] for r in rows], dtype=np.int64)
    prepared = {}
    with Archive(paths.raw, k, False) as arc:
        masks = [np.asarray(arc.reference(r), np.bool_).ravel() for r in rows]
    for d in draws:
        tag = f"both-128-{d}"
        loc, Y = checks.get(root, tag, rows)
        for s in seeds:
            name = f"{tag}-s{s}-main"
            target = dest / (name + ".npz")
            if target.exists() and target.with_suffix(".json").exists():
                continue
            record = paths.primary / k / name
            folders = paths.mapdir / k / name
            docs = read(record / "complete.json")
            accum = torch.zeros((3, 2 * g * 65536), device="cuda", dtype=torch.int64)
            actual = torch.zeros((3, m), device="cuda", dtype=torch.int64)
            est, starts = [], []
            for block, head in sorted(docs["blocks"].items()):
                stock, reports = map_block(record, folders, block, head)
                batch = [stock.fetch(method) for method in NAMES]
                i = int(block)
                starts.append(i)
                n = len(reports)
                assert n == len(batch[0])
                est.extend(
                    [
                        [u[method]["miss_estimate"] for method in ["shared", "half"]]
                        for u in reports
                    ]
                )
                # One row per native site, including repeats of a grid score.
                code = []
                offset = []
                which = []
                take = []
                for a in range(i, i + n):
                    shape = (rows[a]["h"], rows[a]["w"])
                    if shape not in prepared:
                        prepared[shape] = expand(shape)
                    code.append((a - i) * 65536 + prepared[shape])
                    positive = masks[a]
                    cls = (~positive).astype(np.int32)
                    keep = np.ones(positive.shape, np.bool_)
                    keep[loc[a].pixel] = False
                    assert keep.sum() + len(Y[a]) == area[a]
                    assert np.array_equal(positive[loc[a].pixel], Y[a])
                    offset.append((2 * int(lot[a]) + cls) * 65536 + 32767)
                    take.append(keep)
                    which.append(np.full(len(cls), a, np.int32))

                def cat(v):
                    return torch.as_tensor(np.concatenate(v), device="cuda")

                idx = cat(code)
                origin = cat(offset)
                valid = cat(take)
                ids = cat(which)
                unmarked_truth = valid & ((origin // 65536) % 2 == 0)
                b = torch.as_tensor(np.stack(batch), device="cuda")
                for j in range(3):
                    z = b[j].reshape(-1)[idx]
                    accum[j].scatter_add_(0, (origin - z).long(), valid.long())
                    actual[j].scatter_add_(0, ids.long(), (unmarked_truth & (z < 0)).long())
            assert starts[0] == 0 and len(est) == m
            result = accum.view(3, g, 2, 65536).cpu().numpy()
            true = actual.cpu().numpy()
            est = np.asarray(est)
            assert np.array_equal(
                result.sum((2, 3)),
                np.tile(groups @ (area - np.array([len(y) for y in Y])), (3, 1)),
            )
            assert np.array_equal(result[:, :, 0, 32768:].sum(2), true @ groups.T)
            rates = np.vstack([exact_crossing(h, weights) for h in result[:2]])
            signed = 1.0e4 * ((est.T - true[[0, 2]]) @ groups.T) / (groups @ area)[None, :]
            audits = np.abs(signed) @ weights.T / g
            hist = result.sum(1)
            assert hist.max() < 2**32
            sha = [array_digest(v.astype("<u4")) for v in hist]
            np.savez_compressed(target, recall=rates, mae=audits, miss=true, signed=signed)
            save(
                target.with_suffix(".json"),
                dict(
                    methods=list(NAMES),
                    images=m,
                    histogram=sha,
                    total=hist.sum((1, 2)).tolist(),
                ),
            )
            print(k, name, m, round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("--panels", nargs="+", default=PRIMARY)
    p.add_argument("--draws", nargs="+", type=int, default=range(5))
    p.add_argument("--seeds", nargs="+", type=int, default=range(3))
    args = p.parse_args()
    for panel in args.panels:
        evaluate(Paths(args.root, args.maps), panel, args.draws, args.seeds)
