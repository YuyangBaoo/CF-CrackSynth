"""Unregistered retrospective sensitivity to coupling the two soft marginals.
This diagnostic has no access to any data of the prospective study.
"""

import sys, runpy
import torch
import torch.nn.functional as F
import paired_changes as c, contexts as ctx, clean_input, additions

COUPLED = ("union_coupled", "union_coupled_shuffle")


def log_agreement(a, b):
    # The largest feasible same-label mass for two Bernoulli probabilities.
    return torch.logaddexp(F.logsigmoid(torch.minimum(a, b)), F.logsigmoid(-torch.maximum(a, b)))


def robust(z1, z2, a, b, mode, rng, extent=None, safe=None):
    if mode not in COUPLED:
        return additions.additional(z1, z2, a, b, mode, rng, extent=extent, safe=safe)
    if mode == "union_coupled_shuffle":
        z2 = c.reindex(z2, c.assignment(b, rng))
    u = (~a & ~b).to(z1.dtype)
    p, q = z1.sigmoid(), z2.sigmoid()
    common = -(log_agreement(z1, z2) * u).sum() / u.sum().clamp_min(1)
    point = additions.OLD(z1, z2, a, b, "union_pos", rng)

    def direction(s, t, y):
        axes = (1, 2, 3)
        tp = (s * y).sum(axes)
        fn = ((1 - s) * y).sum(axes)
        mass = ((s - t).relu() * u).sum(axes)
        return (1 - (tp + 1.0e-6) / (tp + 0.27 * mass + 0.73 * fn + 1.0e-6)).mean()

    return common + 0.01 * point + direction(p, q, a) + direction(q, p, b)


def verify():
    torch.set_num_threads(1)
    torch.manual_seed(61)
    # Check every feasible joint table at a fixed discrete resolution.
    n = 64
    count = 0
    for p in range(n + 1):
        for q in range(n + 1):
            feasible = []
            for both in range(max(0, p + q - n), min(p, q) + 1):
                off = (p - both, q - both)
                equal = both + (n - p - q + both)
                assert min(off) >= 0 and equal >= 0 and equal + sum(off) == n and min(p, q) >= both
                feasible.append((equal, *off))
                count += 1
            v = max(feasible)
            assert v == (n - abs(p - q), max(p - q, 0), max(q - p, 0))
            assert p * q + (n - p) * (n - q) <= n * v[0]
            assert p * (n - q) >= n * v[1] and q * (n - p) >= n * v[2]
    mx = 0.0
    points = 0
    for _ in range(12):
        z = torch.randn(2, 3, 1, 24, 24, dtype=torch.float64, requires_grad=True)
        x, y = z.unbind()
        a, b = (torch.rand_like(z) < 0.2).unbind()
        p, q = x.sigmoid(), y.sigmoid()
        score = log_agreement(x, y)
        d = float((score.exp() + abs(p - q) - 1).abs().max().detach())
        mx = max(mx, d)
        assert d < 1e-12
        assert torch.allclose(log_agreement(x, x), torch.zeros_like(x), atol=1e-13)
        loss = robust(x, y, a, b, COUPLED[0], None)
        assert torch.allclose(loss, robust(y, x, b, a, COUPLED[0], None), atol=1e-13)
        assert loss <= additions.OLD(x, y, a, b, "union", None) + 1e-9
        dx, dy = torch.autograd.grad(loss, (x, y), retain_graph=True)
        assert not dx[~a & b].any() and not dy[a & ~b].any()
        points += int((a ^ b).sum())
        same = robust(x, x, a, b, COUPLED[0], None)
        gx = torch.autograd.grad(same, x)[0]
        assert gx[~a & ~b].abs().max() < 1e-12
        mixed = torch.tensor([-5.0e3, 0.0, 5.0e3], requires_grad=True)
        v = log_agreement(mixed, -mixed).sum()
        assert torch.isfinite(v) and torch.isfinite(torch.autograd.grad(v, mixed)[0]).all()
    print("Joint tables", count, "single-sided zero derivatives", points, "max residual", mx)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        module = sys.argv.pop(1)
        if module != "retrospective":
            raise ValueError(module)
        clean_input.use()
        ctx.FEASIBLE += COUPLED
        c.objective = robust
        runpy.run_module(module, run_name="__main__", alter_sys=True)
