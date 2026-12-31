"""Reuse a limited number of disjoint decoder contexts while restoring replies."""

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import fit
from .files import file_sha, read, save
from .network import Corrector, distances

ROUTES = ("return", "omit")
STEPS = 2300


class Conditional(Corrector):
    """Correspondence between reply and query uses a common conditional mask."""

    def __init__(self, mode):
        nn.Module.__init__(self)
        self.mode = "learned"
        assert mode in ROUTES
        self.route = mode
        self.compress = nn.Sequential(nn.Linear(29, 24), nn.SiLU(), nn.Linear(24, 6))
        self.fact = nn.Sequential(nn.Linear(19, 24), nn.SiLU(), nn.Linear(24, 6))
        self.post = nn.Sequential(
            nn.Linear(41, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def final(self, q, s):
        evidence = (s.float().clamp_min(0) + 0.15).log().flatten(-2)
        shift = self.post(torch.cat([q, evidence], -1)).squeeze(-1)
        base = q[..., 20] * 4
        return base + shift

    def trainstep(self, x, t, pr, ix, m):
        d = distances(ix, ix)
        keep = ix >= 0
        if self.route == "omit":
            keep = keep & (~m)
        z = self.measured(x, t, d, keep)[0]
        w = (1 - pr) * pr.pow(-0.5) * m
        prob = z.sigmoid()
        l = ((F.softplus(z) - t * z) * w).sum() / w.sum().clamp_min(1.0)
        return l + 0.15 * (1 - (2 * (w * t * prob).sum() + 1) / (1 + (w * (prob + t)).sum()))


def bank(points, contexts, s):
    items = []
    for b in [2, 4]:
        src = contexts / f"complement{b}_{s}"
        for f in sorted(points.glob("*.npz")):
            with np.load(f) as a, np.load(src / f.name) as y:
                np.testing.assert_array_equal(a["ix"], y["ix"])
                t, ix, u, sel = y["t"], a["ix"], y["sam"], y["sel"]
                features = np.concatenate([a["x"], u, sel[..., None]], -1)
                p = a["pr"]
                items.append(
                    [torch.as_tensor(z, device="cuda") for z in (features, t, p, ix, sel)]
                )
    assert len(items) == 108
    return items


def train(items, mode, s, steps=STEPS, builder=Conditional):
    fit.setup(s)
    model = builder(mode).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.00015)
    rng = np.random.default_rng(163911 + s)
    losses = []
    for n in range(steps):
        a = items[rng.integers(len(items))]
        idx = torch.tensor(rng.integers(len(a[0]), size=16), device="cuda")
        optimizer.zero_grad(set_to_none=True)
        loss = model.trainstep(*(v[idx] for v in a))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())
        if (n + 1) % 500 == 0:
            print(n + 1, round(torch.stack(losses[-100:]).mean().item(), 5), flush=True)
    return model.eval(), torch.stack(losses).cpu().numpy()


def restore(folder, route, seed, device="cuda"):
    p = folder / f"{route}_{seed}.pt"
    meta = read(p.with_suffix(".json"))
    assert meta["seed"] == seed and meta["route"] == route and meta["sha256"] == file_sha(p)
    model = Conditional(route)
    model.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    model.eval().requires_grad_(False)
    return model.to(device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("points", "contexts", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--routes", nargs="+", default=ROUTES, choices=ROUTES)
    args = parser.parse_args()
    fit.setup(args.seed)
    args.dest.mkdir(exist_ok=True, parents=True)
    bank1 = bank(args.points, args.contexts, args.seed)
    for route in args.routes:
        net, h = train(bank1, route, args.seed)
        size = sum(p.numel() for p in net.parameters())
        assert size == 5917 and np.isfinite(h).all()
        path = args.dest / f"{route}_{args.seed}.pt"
        torch.save(net.state_dict(), path)
        save(
            path.with_suffix(".json"),
            dict(
                seed=args.seed,
                route=route,
                parameters=size,
                steps=STEPS,
                loss=h.tolist(),
                sha256=file_sha(path),
            ),
        )
        print(
            route,
            args.seed,
            "parameters",
            size,
            "last loss",
            float(h[-100:].mean()),
            flush=True,
        )
