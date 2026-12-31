"""Source refit with the number of additional positives but no sign-location pairing."""

import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import torch

from . import context_fit, fit
from .files import file_sha, read, save
from .network import distances, pool, signs


def class_totals(w, values, held, other):
    """w: B,Q,K,D. other: B,Q,K. held: B,K. A query never uses its own group."""
    extra = other & held[:, None, :]
    counts = torch.bmm(extra.to(values.dtype), values)
    frequencies = counts / extra.sum(-1, keepdim=True).clamp_min(1)
    prompt_weights = w * (other & (~held[:, None, :]))[..., None]
    response = pool(prompt_weights, values)
    mass = (w * extra[..., None]).sum(2)
    return response + mass[..., None] * frequencies[..., None, :]


class Counts(context_fit.Conditional):
    def __init__(self, mode):
        assert mode == "counts"
        super().__init__("return")
        self.route = mode

    def measured(self, x, t, d, valid):
        held = x[..., -1].bool() & valid
        w = self.weights(x, x, d, valid)
        other = (~torch.eye(t.size(1), dtype=torch.bool, device=x.device))[None] & valid[
            :, None, :
        ]
        sums = class_totals(w, signs(t), held, other)
        return (self.final(x, sums),)


def restore(root, seed):
    p = root / f"counts_{seed}.pt"
    meta = read(p.with_suffix(".json"))
    assert meta["seed"] == seed and meta["route"] == "counts" and meta["sha256"] == file_sha(p)
    net = Counts("counts")
    net.load_state_dict(torch.load(p, map_location="cpu", weights_only=True))
    return net.eval().requires_grad_(False).cuda()


def check():
    torch.manual_seed(8176)
    w = torch.rand((1, 6, 6, 6), dtype=torch.float64)
    v = signs(torch.tensor([[0.0, 1.0, 1.0, 0.0, 1.0, 0.0]], dtype=torch.float64))
    hm = torch.tensor([[True, False, True, True, False, True]])
    allowed = (~torch.eye(6, dtype=torch.bool))[None]
    out = class_totals(w, v, hm, allowed)
    for q in range(6):
        idx = torch.where(allowed[0, q] & hm[0])[0]
        tests = []
        for seq in permutations(idx.tolist()):
            rv = v.clone()
            rv[0, idx] = v[0, list(seq)]
            tests.append(pool(w * allowed[..., None], rv)[0, q])
        torch.testing.assert_close(out[0, q], torch.stack(tests).mean(0), rtol=0, atol=2e-15)
        rv = v.clone()
        rv[0, q] = rv[0, q].flip(0)
        torch.testing.assert_close(
            out[0, q], class_totals(w, rv, hm, allowed)[0, q], rtol=0, atol=0
        )
    # Same source initializations and supervision. No held sign predicts itself.
    x = torch.randn((1, 6, 29))
    x[..., -1] = hm
    y = v[..., 0].float()
    ix = torch.arange(6).reshape(1, 6)
    d = distances(ix, ix)
    model = Counts("counts")
    result = model.measured(x, y, d, ix >= 0)[0]
    for q in [0, 2, 3, 5]:
        t = y.clone()
        t[0, q] = 1 - t[0, q]
        assert result[0, q] == model.measured(x, t, d, ix >= 0)[0][0, q]
    print("All permutations matched. No own sign used.", flush=True)


def train(args):
    for seed in args.seeds:
        fit.setup(seed)
        bank = context_fit.bank(args.points, args.contexts, seed)
        net, loss = context_fit.train(bank, "counts", seed, builder=Counts)
        size = sum(x.numel() for x in net.parameters())
        assert size == 5917 and np.isfinite(loss).all()
        args.dest.mkdir(parents=True, exist_ok=True)
        p = args.dest / f"counts_{seed}.pt"
        torch.save(net.state_dict(), p)
        save(
            p.with_suffix(".json"),
            dict(
                seed=seed,
                route="counts",
                steps=len(loss),
                parameters=size,
                sha256=file_sha(p),
                loss=loss.tolist(),
            ),
        )
        restore(args.dest, seed)
        print("COMPLETE", seed, file_sha(p), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("points", "contexts", "dest"):
        parser.add_argument("--" + k, type=Path)
    parser.add_argument("--seeds", type=int, nargs="*", default=[])
    a = parser.parse_args()
    check()
    if a.seeds:
        train(a)
