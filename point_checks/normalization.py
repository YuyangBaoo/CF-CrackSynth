"""Is the relative composition of a neighbourhood sufficient?

Force the total weight per head to be constant when nonempty, before the same
log transform. With a mass of one this is the softmax average of two indicators
using the original clipped pair scores. A mass of 64 changes the effective
smoothing, retaining the input dimensionality, all model weights and loss.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .fit import STEPS, sample, save, setup, source_bank
from .network import Corrector

MASS = {"unscaled": None, "unit": 1.0, "fixed64": 64.0}


class Normalized(Corrector):
    def __init__(self, value):
        super().__init__()
        self.value = value

    def final(self, q, s):
        if self.value is not None:
            s = s * self.value / s.sum(-1, keepdim=True).clamp(min=1.0e-12)
        return super().final(q, s)


def train(bank, key="fixed64", steps=STEPS, seed=0):
    setup(seed)
    gen = np.random.default_rng(862252 + seed)
    net = Normalized(MASS[key]).to(bank[0][0].device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=0.0002)
    hist = []
    for _ in range(steps):
        x, t, p, m, d = sample(bank, gen)
        support = targets = m
        net.train()
        opt.zero_grad(set_to_none=True)
        z = net.measured(x, t, d, support, copy=False)[0]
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


def restore(folder, key, seed, device):
    if key not in ("unit", "fixed64"):
        raise KeyError(key)
    model = Normalized(MASS[key])
    model.load_state_dict(
        torch.load(folder / f"{key}_{seed}.pt", map_location="cpu", weights_only=True)
    )
    return model.to(device).eval().requires_grad_(False)


def refit(bank, reference, folder, seeds, device):
    setup(0)
    data = source_bank(bank, device)
    for seed in seeds:
        for key in MASS:
            net, loss = train(data, key, seed=seed)
            if key == "unscaled":
                old = torch.load(
                    reference / f"learned_{seed}.pt", map_location=device, weights_only=True
                )
                err = max((v - old[k]).abs().max().item() for k, v in net.state_dict().items())
                print("Unscaled replay", seed, len(old), err, flush=True)
            else:
                save(net, loss, folder, seed, key)
                print(key, seed, len(loss), np.mean(loss[-50:]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["bank", "reference", "folder"]:
        p.add_argument(k, type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    refit(a.bank, a.reference, a.folder, a.seeds, a.device)
