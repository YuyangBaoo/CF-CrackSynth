"""Rebuild the correction bank from provider images in the existing study layout."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from .detectors import five_logits, umit
from .fit import BUDGETS, DOMAINS, setup
from .network import GRID, features, look
from .proposal import choose, probability

ROOT = Path(__file__).resolve().parent
NAMES = ("cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack", "tut_crack")


def rows(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.uint8).tobytes()).hexdigest()


def catalog():
    data = rows(ROOT / "sources.csv")
    order = rows(ROOT / "view_order.csv")
    index = rows(ROOT.parent / "study/records/catalog/CPENG9187-INDEX.csv")
    lookup = {v["uid"]: v for v in index}
    assert len({a["rgb256"] for a in data}) == len(data) == 912
    assert len({a["uid"] for a in order}) == len(order)
    assert {r["uid"] for r in data} == {r["uid"] for r in order if int(r["selected"])}
    for r in data + order:
        v = lookup[r["uid"]]
        assert v["role"] == "train" and v["dataset"] == NAMES[DOMAINS.index(r["source"])]
        r.update(image=v["image"], label=v["label"])
    return data, order


def prepare(root, folder, checkpoint, device):
    """Use canonical 8-bit files. Check every array before resampling model responses.

    Reuse the order of the original source batches. Other training RGB images
    in those batches occupy slots only. Only the 912 listed masks are opened.
    """
    data, order = catalog()
    model = umit(checkpoint, device)
    folder.mkdir(parents=True, exist_ok=True)
    for k in DOMAINS:
        views = [r for r in order if r["source"] == k]
        positions = {r["uid"]: int(r["slot"]) for r in views}
        x, y, ids = [], [], []
        for j, r in enumerate(views):
            assert j == int(r["slot"])
            with Image.open(root / r["image"]) as image:
                rgb = np.asarray(
                    image.convert("RGB").resize((GRID, GRID), Image.Resampling.BILINEAR)
                )
            if sha(rgb) != r["rgb256"]:
                raise ValueError("Unexpected image " + r["uid"])
            x.append(rgb)
        x = np.stack(x)
        z = five_logits(model, x)
        for r in data:
            if r["source"] != k:
                continue
            assert len(ids) == int(r["position"])
            with Image.open(root / r["label"]) as mask:
                gt = (
                    np.asarray(mask.convert("L").resize((GRID, GRID), Image.Resampling.NEAREST))
                    > 0
                )
            if sha(x[positions[r["uid"]]]) != r["rgb256"] or sha(gt) != r["mask256"]:
                raise ValueError("Provider content mismatch for " + r["uid"])
            ids.append(r["uid"])
            y.append(gt)
        picks = [positions[t] for t in ids]
        np.savez(
            folder / (k + ".npz"), x=x[picks], y=np.stack(y), z=z[picks], ids=np.asarray(ids)
        )


def masks(y):
    """Original, square dilations by one or two cells, erosion by one cell."""
    u = y.float()[:, None]
    return torch.cat(
        [u, F.max_pool2d(u, 3, 1, 1), F.max_pool2d(u, 5, 1, 2), -F.max_pool2d(-u, 3, 1, 1)], 1
    )


@torch.no_grad()
def bank(folder, out, device, domains=DOMAINS):
    out.mkdir(exist_ok=True, parents=True)
    count = np.ones((GRID, GRID), dtype=np.int32)
    for k in domains:
        with np.load(folder / (k + ".npz"), allow_pickle=False) as pack:
            x, y, z, ids = [pack[m] for m in ("x", "y", "z", "ids")]
        target = masks(torch.as_tensor(y, device=device))
        rgb = torch.as_tensor(x, device=device).permute(0, 3, 1, 2).float() / 255.0
        logs = torch.as_tensor(z, device=device).float()
        f = torch.cat([features(u, v) for u, v in zip(rgb.split(8), logs.split(8))])
        for n in BUDGETS:
            designs = [probability(v, count, n) for v in z]
            for d in range(3):
                loc = [
                    choose(count.shape, a, f"study3/{k}/{i}/{n}/{d}")
                    for a, i in zip(designs, ids)
                ]
                m = max(len(l.pixel) for l in loc)
                idx = np.full((len(z), m), -1, dtype="int64")
                pr = np.ones_like(idx, dtype="float32")
                for r, l in enumerate(loc):
                    idx[r, : len(l.pixel)] = l.pixel
                    pr[r, : len(l.pixel)] = l.pi
                c = torch.as_tensor(idx, device=device)
                t = look(target, c).cpu().numpy()
                a = look(f, c).cpu().numpy()
                np.savez(out / f"{k}_{n}_{d}.npz", x=a, t=t, pr=pr, ix=idx)
        print("Prepared", k, len(x), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of database/canonical")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    setup(0)
    prepare(args.root, args.work / "source", args.checkpoint, args.device)
    bank(args.work / "source", args.work / "points", args.device)


if __name__ == "__main__":
    main()
