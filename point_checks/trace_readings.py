"""Recompute the worked example from an earlier UK masonry photograph.

Use the matching 8-bit white mask. The archive is acquired by the reader.
All outputs are local. The sparse design is the field application default.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import field, prediction
from .audit import quantize
from .files import save
from .fit import restore, setup
from .network import distances, look, pool, signs
from .proposal import cell_ids, tile_sum


@torch.inference_mode()
def trace(net, f, site, y):
    reads = prediction.pack([site], [y], f.device)
    keys = look(f, reads.cell)
    d = distances(reads.cell, reads.cell)
    kernels = net.weights(keys, keys, d, reads.valid)
    v = signs(reads.y)
    sums = pool(kernels, v, True)
    checked, pairs = prediction.inspect(net, f, reads, {})
    return dict(
        weight=kernels[0].cpu().numpy(),
        mass=sums[0].cpu().numpy(),
        one=checked["shared"][0],
        both=pairs[0],
        dist2=d[0].cpu().numpy(),
        descriptors=net.compress(keys)[0].cpu().numpy(),
    )


def run(image, mask, checkpoint, fitted, device, budget, draw, dest):
    setup(0)
    uid, shape, rgb, z = field.from_photo(image, checkpoint, device)
    site = field.draw(uid, shape, z, budget, draw)
    with Image.open(mask) as m:
        raw = np.array(m.convert("L"))
        assert np.isin(raw, [0, 255]).all() and raw.shape == shape
        y = raw.ravel()[site.pixel] // 255
    net = restore(fitted, "learned", 0, device)
    f = prediction.prepare_features(rgb[None], z[None], device)
    base = quantize(z.astype("float32").mean(axis=0))
    maps, [item] = prediction.survey(net, f, base[None], [site], [y], fractions={})
    values = trace(net, f, site, y)
    result = maps["shared"][0]
    n = site.cell.size
    assert values["one"].shape == (n,) and values["both"].shape == (n, n)
    assert np.array_equal(values["one"], np.diag(values["both"]))
    # Independent reference area calculation only after the inspection and map.
    g = raw == 255
    eligible = np.ones_like(g)
    eligible.ravel()[site.pixel] = False
    where = cell_ids(shape)
    held = tile_sum(eligible, where).astype(np.int64)
    positive = tile_sum(g & eligible, where).astype(np.int64)
    item.update(uid=uid, shape=list(shape), expected=budget, draw=draw)
    for key, arr in [("initial", base), ("corrected", result)]:
        actual = arr >= 0
        item[key] = dict(
            tp=int(positive[actual].sum()),
            fp=int((held - positive)[actual].sum()),
            miss=int(positive[~actual].sum()),
        )
    dest.parent.mkdir(exist_ok=True, parents=True)
    save(dest.with_suffix(".json"), item)
    np.savez_compressed(
        dest.with_suffix(".npz"),
        **values,
        site=site.pixel,
        cell=site.cell,
        shape=shape,
        pi=site.pi,
        y=y,
        base=base,
        score=result,
    )
    print(
        image.stem,
        budget,
        draw,
        n,
        int(y.sum()),
        item["initial"],
        item["corrected"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("image", "mask", "checkpoint", "fitted", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--budget", type=int, default=128)
    p.add_argument("--draw", type=int, default=0)
    a = p.parse_args()
    run(a.image, a.mask, a.checkpoint, a.fitted, a.device, a.budget, a.draw, a.dest)
