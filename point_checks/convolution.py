"""Trainable distance-channel U-Net comparison, with full source masks.

The comparator sees the same original images, detector fields, simulated width
changes and measured coordinates. Dense supervision excludes all checked sites.
The guidance channels encode points, disks and continuous distances by sign.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import distance_transform_edt as edt
from torch import nn
from torch.nn import functional as F

from . import fit
from .fit import setup
from .network import features


def hints(v, t):
    a = []
    for pol in [1, 0]:
        px = v[(v >= 0) & (t == pol)]
        d = np.ones(65536, dtype=np.bool_)
        d[px] = False
        dist = np.full((256, 256), np.inf) if not len(px) else edt(d.reshape(256, 256))
        a.append(np.minimum(np.rint(dist * 4), 255).astype(np.uint8))
    return np.stack(a, 0)


def make_hints(source, target):
    target.mkdir(exist_ok=True, parents=True)
    for f in sorted(source.glob("*.npz")):
        with np.load(f, allow_pickle=False) as item:
            idx = item["ix"]
            truth = item["t"]
        out = target / (f.stem + ".npy")
        with ThreadPoolExecutor(max_workers=6) as ex:
            pairs = ex.map(
                hints,
                [i for i in idx for _ in range(4)],
                truth.transpose(0, 2, 1).reshape(-1, idx.shape[1]),
            )
            vals = np.stack(list(pairs))
        vals = vals.reshape(len(idx), 4, 2, 256, 256)
        assert (vals == 0).sum() == (idx >= 0).sum() * 4
        np.save(out, vals)


def block(c, d):
    return nn.Sequential(
        nn.Conv2d(c, d, 3, padding=1, bias=False),
        nn.GroupNorm(4, d),
        nn.SiLU(),
        nn.Conv2d(d, d, 3, padding=1, bias=False),
        nn.GroupNorm(4, d),
        nn.SiLU(),
    )


class GuidanceUNet(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.ModuleList(
            [
                block(a, b)
                for a, b in [
                    (26 if mode == "profile_unet" else 18, 16),
                    (16, 24),
                    (24, 32),
                    (32, 48),
                    (48, 64),
                ]
            ]
        )
        self.decoder = nn.ModuleList(
            [block(a + b, a) for a, b in [(48, 64), (32, 48), (24, 32), (16, 24)]]
        )
        self.read = nn.Conv2d(16, 1, 1)

    def forward(self, f, d):
        if self.mode != "profile_unet":
            f = f[:, :12]
        near = (d == 0.0).float()
        disk = (d <= 5.0).float()
        smooth = (-d / 14.0).exp()
        feats = torch.cat([near, disk, smooth], 1)
        x = torch.cat([f, feats], 1).contiguous(memory_format=torch.channels_last)
        skips = []
        for i, mod in enumerate(self.encoder):
            if i:
                x = F.avg_pool2d(x, 2)
            x = mod(x)
            skips.append(x)
        for mod, skip in zip(self.decoder, reversed(skips[:-1])):
            x = mod(
                torch.cat(
                    [
                        F.interpolate(
                            x, scale_factor=2.0, mode="bilinear", align_corners=False
                        ),
                        skip,
                    ],
                    1,
                )
            )
        z = self.read(x)[:, 0].float()
        z = z + f[:, 8] / 0.24
        return z


def training_set(root):
    a = {}
    path = root / "source"
    for k in "01234t":
        item = np.load(path / (k + ".npz"))
        x = torch.as_tensor(item["x"], device="cuda").permute(0, 3, 1, 2).float() / 255.0
        y = torch.as_tensor(item["y"], device="cuda")
        z = torch.as_tensor(item["z"], device="cuda").float()
        f = torch.cat([features(im, r).half() for im, r in zip(x.split(12), z.split(12))])
        heat = torch.as_tensor(
            np.stack([np.load(f) for f in sorted((root / "hints").glob(k + "_*.npy"))]),
            device="cuda",
        )
        assert heat.shape == (9, len(x), 4, 2, 256, 256)
        masks = y[:, None].float()
        variants = torch.cat(
            [
                masks,
                F.max_pool2d(masks, 3, 1, 1),
                F.max_pool2d(masks, 5, 1, 2),
                -F.max_pool2d(-masks, 3, 1, 1),
            ],
            1,
        )
        a[k] = (f, variants, heat)
    return a


def batch(b, g, m=8, perturb=True):
    x, y, h = b[g.choice(list(b))]
    k = torch.as_tensor(g.integers(len(y), size=m), device="cuda")
    ix = torch.as_tensor(g.integers(len(h), size=m), device="cuda")
    th = torch.as_tensor(
        g.choice([0, 1, 2, 3], size=m, p=[0.65, 0.20, 0.10, 0.05]), device="cuda"
    )
    if not perturb:
        th = th * 0
    f, y, r = x[k].float(), y[k, th].float(), h[ix, k, th].float() / 4.0
    for w in [-1, -2]:
        if g.integers(2):
            f, y, r = f.flip(w), y.flip(w), r.flip(w)
    return f, y, r


def train(root, folder, seed, key="distance_unet", steps=8000):
    setup(seed)
    g = np.random.default_rng(864133 + seed)
    b = training_set(root)
    net = GuidanceUNet(key).cuda().to(memory_format=torch.channels_last)
    print("parameters", sum(v.numel() for v in net.parameters()), flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.02)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00008)
    history = []
    tic = time.monotonic()
    for i in range(steps):
        f, y, d = batch(b, g, perturb=True)
        valid = (d.min(1).values > 0.0).float()
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(f, d)
        ce = ((F.softplus(z) - z * y) * valid).sum() / valid.sum()
        a = z.sigmoid()
        dice = (2.0 * (a * y * valid).sum() + 1.0) / (((a + y) * valid).sum() + 1.0)
        obj = ce + 0.20 * (1.0 - dice)
        obj.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        lr.step()
        history.append(obj.detach())
        if i % 500 == 0 or i == steps - 1:
            print(
                i,
                float(ce.detach()),
                float(dice.detach()),
                "s",
                round(time.monotonic() - tic, 1),
                flush=True,
            )
    fit.save(net, torch.stack(history).cpu().tolist(), folder, seed, key)


def restore(folder, seed=0, device="cuda", key="distance_unet"):
    net = GuidanceUNet(key)
    net.load_state_dict(
        torch.load(folder / f"{key}_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return net.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def predict(net, f, loc, labels):
    dist = np.stack([hints(place.cell, value) for place, value in zip(loc, labels)])
    d = torch.as_tensor(dist, device=f.device).float() / 4.0
    return net(f, d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    if a.prepare:
        make_hints(a.work / "points", a.work / "hints")
    train(a.work, a.output, a.seed, "profile_unet" if a.profile else "distance_unet")
