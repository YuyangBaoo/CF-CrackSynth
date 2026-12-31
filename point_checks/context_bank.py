"""Source contexts, a disjoint set of targets and exact deletion in the update."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from . import detectors, fit, sam_train
from . import sam_features as sf
from .files import read, seq, verify
from .network import look


def planes(u):
    a = u[:, None]
    p = (0.5 * a).sigmoid()
    return torch.cat(
        [
            a.clamp(-15, 15) * 0.25,
            p,
            F.avg_pool2d(p, 9, 1, 4),
            F.max_pool2d(p, 3, 1, 1),
            F.max_pool2d(p, 9, 1, 4),
            F.max_pool2d(p, 25, 1, 12),
            -F.max_pool2d(-p, 3, 1, 1),
            -F.max_pool2d(-p, 9, 1, 4),
        ],
        1,
    )


@torch.no_grad()
def sourcebank(d, base, net, b, seed, rng, folder, features, output):
    ff = features / (d + ".npy")
    verify(ff, read(ff.with_suffix(".json"))["sha256"])
    maps = torch.as_tensor(np.load(ff, mmap_mode="c"), device="cuda")
    src = np.load(folder / "source" / (d + ".npz"))
    z = torch.tensor(src["z"].astype("float32").mean(1), device="cuda")
    n = len(z)
    out = []
    groups = {}
    for p in sorted((folder / "points").glob(d + "_*.npz")):
        with np.load(p) as a:
            ix, tt = a["ix"], a["t"]
        kind = rng.choice(4, size=n, p=fit.PROFILES)
        t = tt[np.arange(n), :, kind]
        ix = ix.copy()
        use = np.zeros(ix.shape, bool)
        for i, row in enumerate(ix):
            ok = row >= 0
            l = int(ok.sum())
            qq = rng.permutation(l)
            sel = qq[: max(1, l // b)]
            ask = qq[max(1, l // b) :]
            use[i, sel] = True
            sites = row[ask]
            assert np.all(sites >= 0) and np.all(ok[:l]) and not np.isin(row[sel], sites).any()
            groups.setdefault(len(ask), []).append((len(out), i, sites, t[i, ask]))
        out.append(
            dict(name=p.stem, t=t, sel=use, ix=ix, sam=np.zeros((*ix.shape, 8), np.float32))
        )
    for _, data in sorted(groups.items()):
        for sl in seq(len(data), 16):
            tasks, rows, sites, labels = zip(*data[sl])
            i = torch.as_tensor(rows, device="cuda")
            xx = torch.as_tensor(np.stack(sites), device="cuda")
            yy = torch.as_tensor(np.stack(labels), device="cuda")
            feat = sf.unpack(maps[i].float())
            prompts = sam_train.inputs(base, z[i], xx, yy)
            decoded = sam_train.decode(net, feat, prompts)
            feat = planes(decoded)
            for a, (task, row) in enumerate(zip(tasks, rows, strict=True)):
                idx = torch.as_tensor(out[task]["ix"][row : row + 1], device="cuda")
                out[task]["sam"][row] = look(feat[a : a + 1], idx)[0].cpu().numpy()
    target = output / f"complement{b}_{seed}"
    target.mkdir(exist_ok=True, parents=True)
    for item in out:
        name = item.pop("name")
        np.savez(target / (name + ".npz"), **item)


def context(b, seed, folder, features, checkpoint, states, output):
    fit.setup(seed)
    sam = detectors.sam(checkpoint)
    base = sam.model
    net = sam_train.load_state(base.sam_mask_decoder, states, seed)
    rng = np.random.default_rng(7829520 + seed)
    tic = time.perf_counter()
    for d in fit.DOMAINS:
        sourcebank(d, base, net, b, seed, rng, folder, features, output)
        print("built", d, b, seed, round(time.perf_counter() - tic, 1), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "features", "checkpoint", "direct", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    for b in [2, 4]:
        context(b, a.seed, a.folder, a.features, a.checkpoint, a.direct, a.output)
