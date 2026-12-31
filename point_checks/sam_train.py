"""Fit SAM 2.1 Small mask decoding to the same source bank as the guided U-Net.

The mask prompt is the fixed detector's logit mean. For direct prompting,
the point prompt contains all signed checks. For an image-only prior,
withhold all point tokens. The same optimizer and target are used. Batch records by realized prompt count to avoid padding any
annotator input. The single-mask output is supervised everywhere except the
measured sites. No external survey data are used to fit this control.
"""

import argparse
import copy
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .detectors import sam
from .files import file_sha, read, save
from .fit import BUDGETS, DOMAINS, PROFILES, setup
from .sam_features import WIDTH, unpack
from .source import masks

STEPS = 8000
BS = 8
KEY = "sam_decoder"
RATE = 1e-4


class SourceSet:
    def __init__(self, source, points, cache, device):
        self.d = device
        self.labels = []
        self.prior = []
        self.index = defaultdict(list)
        order = []
        weights = []
        data = []
        done = 0
        for dom in DOMAINS:
            with np.load(source / (dom + ".npz")) as p:
                y, z = p["y"], p["z"]
            n = len(y)
            data.append((cache / (dom + ".npy"), n))
            self.labels.append(masks(torch.tensor(y, device=device)).to(torch.uint8))
            self.prior.append(torch.tensor(z.astype(np.float32).mean(1), device=device))
            for n_expected in BUDGETS:
                for draw in range(3):
                    with np.load(points / f"{dom}_{n_expected}_{draw}.npz") as a:
                        for i, cells in enumerate(a["ix"]):
                            c = cells[cells >= 0]
                            assert np.unique(c).size == len(c)
                            self.index[len(c)].append((done + i, c))
                            order.append(len(c))
                            weights.append(1.0 / n)
            done += n
        self.labels = torch.cat(self.labels)
        self.prior = torch.cat(self.prior)
        self.f = torch.empty((done, WIDTH), dtype=torch.float16, device=device)
        idx = 0
        for path, n in data:
            assert file_sha(path) == read(path.with_suffix(".json"))["sha256"]
            x = np.load(path, mmap_mode="c")
            assert x.shape == (n, WIDTH) and x.dtype == np.float16
            self.f[idx : idx + n].copy_(torch.from_numpy(x))
            idx += n
        self.counts = np.array(order)
        self.prob = np.array(weights)
        self.prob /= self.prob.sum()
        self.table = {}
        for j, items in self.index.items():
            a = np.array([i for i, _ in items])
            w = self.prob[self.counts == j]
            self.table[j] = a, np.stack([c for _, c in items]), w / w.sum()
        assert done == 912 and len(order) == 9 * done

    def batch(self, rng):
        j = rng.choice(self.counts, p=self.prob)
        a, c, w = self.table[j]
        choose = rng.choice(len(a), size=BS, p=w)
        ids = torch.tensor(a[choose], device=self.d)
        kind = torch.tensor(rng.choice(4, size=BS, p=PROFILES), device=self.d)
        cells = torch.tensor(c[choose], device=self.d)
        z = self.prior[ids]
        y = self.labels[ids, kind].float()
        checked = y.flatten(1).gather(1, cells)
        valid = torch.ones_like(y).flatten(1).scatter_(1, cells, 0.0).reshape_as(y)
        return unpack(self.f[ids].float()), z, cells, checked, y, valid


def inputs(model, z, cells, checked, image_only=False):
    xy = torch.stack((cells % 256, cells // 256), -1).float() * (model.image_size / 256.0)
    encoder = model.sam_prompt_encoder
    with torch.no_grad():
        points = None if image_only else (xy, checked.to(torch.int32))
        sparse, dense = encoder(points=points, boxes=None, masks=z[:, None])
        pos = encoder.get_dense_pe()
    return (sparse, dense, pos)


def decode(net, feats, prompts):
    sparse, dense, pos = prompts
    return net(
        image_embeddings=feats[0],
        image_pe=pos,
        sparse_prompt_embeddings=sparse,
        dense_prompt_embeddings=dense,
        high_res_features=list(feats[1:]),
        multimask_output=False,
        repeat_image=False,
    )[0][:, 0].float()


def trainable(net):
    net.requires_grad_(True)
    # These projections are already in the fixed, cached image representation.
    for key, value in net.named_parameters():
        if key.startswith(
            ("conv_s0.", "conv_s1.", "iou_prediction_head.", "pred_obj_score_head.")
        ):
            value.requires_grad_(False)
        if key.startswith("output_hypernetworks_mlps.") and not key.startswith(
            "output_hypernetworks_mlps.0."
        ):
            value.requires_grad_(False)
    return {k: v for k, v in net.named_parameters() if v.requires_grad}


def state(net):
    return {k: v.detach().cpu() for k, v in net.named_parameters() if v.requires_grad}


def publish(net, history, seed, folder):
    folder.mkdir(exist_ok=True, parents=True)
    f = folder / f"{KEY}_{seed}.pt"
    torch.save(state(net), f)
    save(
        f.with_suffix(".json"),
        dict(
            seed=seed,
            steps=len(history),
            loss=history,
            parameters=sum(v.numel() for v in state(net).values()),
            sha256=file_sha(f),
        ),
    )


def load_state(base, folder, seed):
    f = folder / f"{KEY}_{seed}.pt"
    metadata = read(f.with_suffix(".json"))
    assert file_sha(f) == metadata["sha256"] and metadata["seed"] == seed
    record = torch.load(f, map_location="cpu", weights_only=True)
    net = copy.deepcopy(base)
    assert set(record) == set(trainable(net))
    net.load_state_dict(record, strict=False)
    return net.requires_grad_(False).eval()


def train(data, model, seed, output, steps=STEPS, image_only=False):
    setup(seed)
    rng = np.random.default_rng(861901 + seed)
    net = model.sam_mask_decoder
    assert not net.dynamic_multimask_via_stability
    params = trainable(net)
    net.train()
    print("Mask decoder parameters", sum(a.numel() for a in params.values()), flush=True)
    opt = torch.optim.AdamW(params.values(), lr=RATE, weight_decay=0.02)
    adjust = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=RATE * 0.05)
    history = []
    tic = time.monotonic()
    for i in range(steps):
        f, z, c, r, y, valid = data.batch(rng)
        prompt = inputs(model, z, c, r, image_only)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a = decode(net, f, prompt)
        loss = ((F.softplus(a) - a * y) * valid).sum() / valid.sum()
        prob = a.sigmoid()
        dice = (2 * (prob * y * valid).sum() + 1) / (1 + ((prob + y) * valid).sum())
        obj = loss + 0.20 * (1.0 - dice)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.5)
        opt.step()
        adjust.step()
        history.append(obj.detach())
        if i == 0 or (i + 1) % 250 == 0 or i == steps - 1:
            latest = torch.stack(history[-250:]).cpu().numpy()
            assert np.isfinite(latest).all()
            print(
                seed, i + 1, float(latest.mean()), round(time.monotonic() - tic, 1), flush=True
            )
    publish(net, torch.stack(history).cpu().numpy().tolist(), seed, output)
    return net.eval().requires_grad_(False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "points", "features", "checkpoint", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--image-only", action="store_true")
    a = p.parse_args()
    setup(a.seed)
    base = sam(a.checkpoint)
    bank = SourceSet(a.source, a.points, a.features, "cuda")
    train(bank, base.model, a.seed, a.output, a.steps, a.image_only)


if __name__ == "__main__":
    main()
