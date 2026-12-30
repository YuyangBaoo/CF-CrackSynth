"""Compare CPU inference to the two archived Figure 5 cases using provider images and masks."""

import argparse
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from check_fits import HERE, checked_package, record
from predict import detector, forward, load_image
from native_scores import owners

DATA = HERE / "plates/data"


def originals(directory, key):
    meta = record(DATA / "masonry.json")[str(key)]
    with ZipFile(directory / "masonry_crack_images.zip") as images:
        raw = images.read(meta["source"]["file"])
    with Image.open(io.BytesIO(raw)) as photo:
        rgb = photo.convert("RGB")
        assert hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest() == meta["digest"]
    grid, dims = load_image(io.BytesIO(raw))
    assert hashlib.sha256(grid.tobytes()).hexdigest() == meta["grid"]
    with ZipFile(directory / "masonry_crack_masks.zip") as masks:
        mask = masks.read(meta["source"]["mask"])
    assert hashlib.sha256(mask).hexdigest() == meta["annotation"]
    with Image.open(io.BytesIO(mask)) as im:
        y = np.asarray(im.convert("L")) == 255
    assert list(y.shape) == dims
    return grid, y


def compare(name, net, fit, key, grid, y):
    r = forward(net, fit, grid)
    meta = record(DATA / "scores" / (name + ".json"))
    assert (r["state"], r["source_cut"]) == (meta["model"]["tensor"], meta["model"]["cut"])
    with np.load(DATA / "cases" / (name + ".npz"), allow_pickle=False) as z:
        assert z["hash"].item() == meta["model"]["logits"]
        old = z["logits"][z["indices"].tolist().index(key - 1)]
    new = r["logits"]
    assert new.shape == old.shape and np.isfinite(old).all()
    threshold = meta["cuts"]["0.01"]["logit"]
    # These are whole cells above the stored survey boundary as drawn in Fig. 5.
    # Do not choose a new threshold from just the two illustrated images.
    a, b = old > threshold, new > threshold
    source_diff = np.count_nonzero((old.astype(float) >= r["source_logit"]) != r["source_mask"])
    err = np.abs(r["probability"] - expit(old.astype(float)))
    index = np.ix_(owners(y.shape[0]), owners(y.shape[1]))
    old_mask, new_mask = a[index], b[index]
    old_tp, old_fp = int((old_mask & y).sum()), int((old_mask & ~y).sum())
    with np.load(DATA / "scores" / (name + ".npz"), allow_pickle=False) as z:
        assert (old_tp, old_fp, int(y.sum())) == tuple(
            z[v][key - 1] for v in ("whole_tp", "whole_fp", "pos"))
    new_tp, new_fp = int((new_mask & y).sum()), int((new_mask & ~y).sum())
    print(f"{key:03d} {name} mean/max abs probability diff {err.mean():.7g}/{err.max():.7g} "
          f"changed cells at source/Fig. 5 cutoffs {source_diff}/{np.count_nonzero(a != b)} "
          f"reference TP/FP {old_tp}/{old_fp} CPU TP/FP {new_tp}/{new_fp}")
    return old_tp, new_tp


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="common_0.zip")
    parser.add_argument("masonry", type=Path, help="Folder of original masonry archives.")
    args = parser.parse_args()
    torch.set_num_threads(1)
    inputs = {k: originals(args.masonry, k) for k in (41, 19)}
    tp = {}
    with checked_package(args.archive) as (z, fits):
        for arm in ("direct", "union"):
            name = "0_0_" + arm
            net = detector(z, fits[name])
            for k, (grid, y) in inputs.items():
                tp[k, arm] = compare(name, net, fits[name][0], k, grid, y)
    for k, (_, y) in inputs.items():
        delta = 100 * (np.array(tp[k, "union"]) - tp[k, "direct"]) / y.sum()
        print(f"{k:03d} recall difference in points, archive and CPU {delta[0]:+.6f} {delta[1]:+.6f}")
    print("Descriptive comparison at fixed cutoffs. Numerical differences can depend on the build.")


if __name__ == "__main__":
    main()
