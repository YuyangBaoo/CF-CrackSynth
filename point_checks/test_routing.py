"""Test removal of an entire stratum by changing its reply and position."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import context_fit, detectors, fit, fixed_count, sam_train
from . import route_maps as rm
from .proposal import Locations


def support():
    for b in [1, 2, 4, 8, 16, 32, 64, 128]:
        s = rm.group_access(128, b, "cpu").numpy()
        for i in range(128):
            assert set(s[i % b]) == {j for j in range(128) if j % b != i % b}
            assert len(s[i % b]) == 128 - 128 // b
    print("Every prompt domain checked.")


@torch.inference_mode()
def probe(args):
    fit.setup(0)
    raw = np.load(args.source / "0.npz")
    z, x, y = [raw[k][:2] for k in ["z", "x", "y"]]
    pairs = [fixed_count.plan((256, 256), a, 128, f"probe-fixed|{i}") for i, a in enumerate(z)]
    g = np.stack([v[0] for v in pairs])
    sites = [v[1] for v in pairs]
    real = [a.ravel()[b.pixel] for a, b in zip(y, sites)]
    sam = detectors.sam(args.checkpoint)
    dec = sam_train.load_state(sam.model.sam_mask_decoder, args.direct, 0)
    h = {name: context_fit.restore(args.routed, name, 0) for name in context_fit.ROUTES}
    p = fit.restore(args.fitted, "learned", 0)
    feat = rm.embed(sam, x)
    maps = rm.maps(sam.model, dec, feat, h, p, x, z, sites, real, g)
    assert set(maps) == set(rm.NAMES)
    for i, u in enumerate(sites):
        assert (g[i].ravel()[u.cell] == np.arange(128)).all()
    for group in [0, 51, 127]:
        new = []
        t = [v.copy() for v in real]
        for i, v in enumerate(sites):
            pt = np.flatnonzero((g[i].ravel() == group) & (np.arange(65536) != v.cell[group]))[
                0
            ]
            cc = v.cell.copy()
            cc[group] = pt
            t[i][group] = 1 - int(t[i][group])
            new.append(Locations(v.shape, cc.copy(), cc, v.pi, v.split))
        res = rm.maps(sam.model, dec, feat, h, p, x, z, new, t, g)
        print(group, {k: int((res[k] != b).sum()) for k, b in maps.items()}, flush=True)
        for name, b in maps.items():
            if name == "all":
                continue
            sel = (g % 8 == group % 8) if name in ("omit", "eight", "drop") else (g == group)
            np.testing.assert_array_equal(res[name][sel], b[sel])
            assert (res[name] != b).any()
    print("Both positions and replies changed. Exactly equal in the omitted group.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true")
    for key in ["source", "checkpoint", "direct", "fitted", "routed"]:
        parser.add_argument("--" + key, type=Path)
    args = parser.parse_args()
    support()
    if args.probe:
        probe(args)
