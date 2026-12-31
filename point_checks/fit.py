"""Training the point-conditioned corrector and matched controls on source images."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .network import Corrector, distances

MODES = ("learned", "image", "radial", "bilateral", "global", "distance", "appearance")
OPTIONS = ("copy", "disjoint", "original")
DOMAINS = ("0", "1", "2", "3", "4", "t")
BUDGETS = (32, 64, 128)
PROFILES = (0.65, 0.20, 0.10, 0.05)
STEPS = 1400


def setup(s):
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.set_num_threads(2)
    random.seed(s)
    np.random.seed(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False


def source_bank(path, device):
    files = sorted(path.glob("*.npz"))
    required = {f"{k}_{n}_{d}.npz" for k in DOMAINS for n in BUDGETS for d in range(3)}
    if {p.name for p in files} != required:
        raise ValueError("Unexpected point-bank contents")
    out = []
    for p in files:
        with np.load(p, allow_pickle=False) as a:
            x, t, pr, ix = [
                torch.as_tensor(a[k], device=device) for k in ("x", "t", "pr", "ix")
            ]
        out.append([x, t, pr, ix, distances(ix, ix)])
    return out


def sample(bank, gen, original=False, bs=12):
    a = bank[gen.integers(len(bank))]
    take = torch.as_tensor(gen.integers(len(a[0]), size=bs), device=a[0].device)
    x, labels, p, idx, d = [v[take] for v in a]
    profile = torch.as_tensor(gen.choice(4, size=bs, p=PROFILES), device=x.device)
    if original:
        profile = profile * 0
    t = labels.gather(-1, profile[:, None, None].expand(-1, x.size(1), 1))[:, :, 0]
    return x, t, p, idx >= 0, d


def train(bank, key="learned", steps=STEPS, seed=0):
    setup(seed)
    gen = np.random.default_rng(862252 + seed)
    if key not in MODES + OPTIONS:
        raise ValueError(key)
    net = Corrector(key if key in MODES else "learned").to(bank[0][0].device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0002)
    hist = []
    for _ in range(steps):
        x, t, p, m, d = sample(bank, gen, original=key == "original")
        support = targets = m
        if key == "disjoint":
            support = m & (torch.rand(t.shape, device=t.device) < 0.5)
            targets = m & (~support)
        net.train()
        opt.zero_grad(set_to_none=True)
        z = net.measured(x, t, d, support, copy=key == "copy")[0]
        ce = F.softplus(z) - z * t
        # A stabilized training loss. The design identities concern evaluation.
        w = (1.0 - p) * p.pow(-0.5) * targets
        denom = w.sum().detach().clamp_min(1.0) / len(x)
        pr = z.sigmoid()
        loss = (ce * w).sum() / (denom * len(x))
        loss = loss + 0.15 * (1 - (2 * (w * t * pr).sum() + 1) / (1.0 + (w * (pr + t)).sum()))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        opt.step()
        schedule.step()
        hist.append(loss.detach())
    losses = torch.stack(hist).cpu().numpy()
    if not np.isfinite(losses).all():
        raise RuntimeError("Non-finite loss")
    return net.eval(), losses.tolist()


def save(net, history, folder, seed, key):
    folder.mkdir(exist_ok=True, parents=True)
    stem = folder / f"{key}_{seed}"
    torch.save(net.state_dict(), stem.with_suffix(".pt"))
    metadata = dict(mode=net.mode, key=key, seed=seed, updates=len(history), loss=history)
    stem.with_suffix(".json").write_text(json.dumps(metadata, allow_nan=False))


def restore(folder, key="learned", seed=0, device="cuda"):
    stem = folder / f"{key}_{seed}"
    spec = json.loads(stem.with_suffix(".json").read_text())
    net = Corrector(spec["mode"])
    net.load_state_dict(
        torch.load(stem.with_suffix(".pt"), map_location="cpu", weights_only=True), strict=True
    )
    return net.to(device).eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--arms", nargs="+", default=["learned"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    setup(args.seed)
    bank = source_bank(args.bank, args.device)
    for key in args.arms:
        net, losses = train(bank, key, seed=args.seed)
        save(net, losses, args.output, args.seed, key)
        print(key, args.seed, "loss", np.mean(losses[-50:]), flush=True)


if __name__ == "__main__":
    main()
