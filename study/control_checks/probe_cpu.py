"""First-pass CPU re-rendering. Inputs are existing paired training scenes and frozen states.
No validation or test observations, gradients through model weights, or model selection.
Run from the prepared study directory with the original core and paired modules on PYTHONPATH.
"""

import argparse
import gc
import json
import time
from pathlib import Path

import anchors
import intervention
import material
import multirange
import numpy as np
import paired_changes as edits
import render_cpu
import torch
from direction import summarize
from scipy.ndimage import distance_transform_edt as edt
from skimage.morphology import skeletonize


def prepared():
    with np.load("dev/tut_crack_proxy.npz", allow_pickle=False) as f:
        ids, rgb = edits.choose(f["id"].tolist(), f["x"])
    with np.load("truth_tut14.npz", allow_pickle=False) as f:
        assert ids == f["ids"].tolist() and edits.digest(rgb) == str(f["rgb"])
        native = f["label"]
        assert native.shape == (64, 256, 256) and native.sum() == 127397
    return rgb, torch.as_tensor(native)[:, None]


class SelectedBases:
    # Keep only packed masks on the CPU. Indices and the order of random draws
    # exactly match basis() and shocks() in paired_changes.py.
    def __init__(self, masks):
        self.use = np.flatnonzero(masks.any((1, 2)))
        self.masks = np.packbits(masks, axis=-1)

    def __len__(self):
        return len(self.use)

    def __getitem__(self, indices):
        result = np.empty((len(indices), 1, 256, 256), dtype=np.float32)
        for j, i in enumerate(self.use[indices]):
            mask = np.unpackbits(self.masks[i], axis=-1).astype(bool)
            result[j, 0] = edt(~skeletonize(mask))
        return torch.as_tensor(result)


def basis(source):
    with np.load(Path("dev") / (source + "_train.npz"), allow_pickle=False) as f:
        return SelectedBases(f["y"])


def stream(net, x):
    with torch.no_grad():
        ans = []
        for part in x.transpose(0, 1).reshape(-1, 3, 256, 256).split(2):
            v = dict(multirange.representations(part.float() / 255.0, ["hybrid"]))["hybrid"]
            filt = v.mul(255).round().byte().float() / 255.0
            ans.append(net(filt))
        return torch.cat(ans).chunk(2)


def run(net, rgb, native, src_basis, source_index, seed, phase, out, batches):
    key = str(source_index) + "_" + str(seed) + "_union"
    record = Path("common/fit") / (key + ".json")
    src = material.D[source_index]
    meta = json.loads(record.read_bytes())
    assert meta["source"] == src and meta["arm"] == "union" and meta["seed"] == seed
    assert meta["base"] == "real" and meta["view"] == "hybrid" and meta["target"] == "tutproxy"
    if phase == "before":
        state, path = meta["anchor"], Path("../A") / src / str(seed) / "anchor.pt"
    else:
        state = meta["state"]
        path = Path("frozen") / (state + ".pt")
    report = out / (key + "_" + phase + ".json")
    if report.exists():
        done = json.loads(report.read_bytes())
        assert done["sha"] == state and len(done["batches"]) == batches
        return
    timer = time.monotonic()
    weights = torch.load(path, map_location="cpu", weights_only=True)
    assert anchors.state_hash(weights) == state
    net.load_state_dict(weights)
    del weights
    order = intervention.epochs(64, 800, 70211 + seed)[:64]
    assert sorted(order) == list(range(64))
    # The original renderer draws 32 pairs at a time. Its first 64 form a full pass.
    xy, ab, fringe = render_cpu.shocks(rgb, src_basis, seed, n=64, with_support=True)
    values = []
    for i in range(batches):
        j = slice(i * 8, i * 8 + 8)
        x, y = stream(net, xy[j])
        a, b = ab[j].unbind(1)
        numbers, error = summarize(x, y, a, b, native[order[j]], fringe[j].any(1), check=True)
        values.append(dict(batch=i, counts=numbers, max_abs_error=error))
    data = dict(
        key=key,
        phase=phase,
        sha=state,
        source=src,
        seed=seed,
        inputs=edits.digest(xy),
        cores=edits.digest(ab),
        support=edits.digest(fringe),
        order=list(map(int, order)),
        batches=values,
    )
    with report.open("x", encoding="utf8") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False)
    print(
        key,
        phase,
        batches,
        "max_err",
        max(x["max_abs_error"] for x in values),
        "native",
        sum(x["counts"]["all/crack/sites"] for x in values),
        "s",
        round(time.monotonic() - timer, 1),
        flush=True,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--sources", type=int, nargs="+", default=list(range(5)))
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rgb, truth = prepared()
    net = material.model().cpu().eval().requires_grad_(False)
    assert sum(p.numel() for p in net.parameters()) == 14328209
    for j in [0] if args.pilot else args.sources:
        src_basis = basis(material.D[j])
        for seed in range(1 if args.pilot else 3):
            for phase in ["after"] if args.pilot else ["after", "before"]:
                run(net, rgb, truth, src_basis, j, seed, phase, args.out, 1 if args.pilot else 8)
        del src_basis
        gc.collect()
