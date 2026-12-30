"""Secondary mechanistic tests. No change to the registered arms.
Run this file as a wrapper to use new labels with any standard entry point.
"""

from __future__ import annotations
import sys, runpy
import torch
import torch.nn.functional as F
import anchors, paired_changes as c, contexts as q

NEW = ("union_self", "union_mse", "direct_kl", "union_balanced")
OLD = c.objective


def independent(z1, z2, a, b):
    """Pointwise confidence terms on the same U, without cross-prediction interactions."""
    u = (~a & ~b).float()

    def local(z, y):
        p = z.sigmoid()
        collision = -torch.logaddexp(2 * F.logsigmoid(z), 2 * F.logsigmoid(-z))
        mean = (u * collision).sum() / u.sum().clamp_min(1)
        point = (F.softplus(-z) * y).sum() / y.sum().clamp_min(1)
        reduce = (1, 2, 3)
        tp = (p * y).sum(reduce)
        fn = ((1 - p) * y).sum(reduce)
        fp = (p * (1 - p) * u).sum(reduce)
        ratio = (1 - (tp + 1e-6) / (tp + 0.27 * fp + 0.73 * fn + 1e-6)).mean()
        return 0.5 * mean + 0.01 * point + ratio

    return local(z1, a) + local(z2, b)


def additional(z1, z2, a, b, mode, rng, extent=None, safe=None):
    if mode not in NEW:
        return OLD(z1, z2, a, b, mode, rng, extent=extent, safe=safe)
    if mode == "union_self":
        return independent(z1, z2, a, b)
    p = z1.sigmoid()
    q2 = z2.sigmoid()
    u = (~a & ~b).float()
    den = u.sum().clamp_min(1)
    if mode == "direct_kl":
        sym = 0.5 * ((p - q2) * (z1 - z2) * u).sum() / den
        return anchors.seg(z1, a) + anchors.seg(z2, b) + sym
    if mode == "union_mse":
        # Positive-only supervision on the cores plus ordinary probability consistency on U.
        mse = ((p - q2).square() * u).sum() / den
        return OLD(z1, z2, a, b, "union_pos", rng) + mse
    if mode == "union_balanced":
        # Remove self-confidence terms in both factors. The identity is exact before taking ratios.
        z = torch.logaddexp(
            F.logsigmoid(z1) + F.logsigmoid(z2), F.logsigmoid(-z1) + F.logsigmoid(-z2)
        )

        def lognorm(v):
            return torch.logaddexp(2 * F.logsigmoid(v), 2 * F.logsigmoid(-v))

        diff = (0.5 * (lognorm(z1) + lognorm(z2)) - z) * u
        gap = 0.5 * (p - q2).square() * u
        axes = (1, 2, 3)

        def term(s, y):
            tp = (s * y).sum(axes)
            fn = ((1 - s) * y).sum(axes)
            return (1 - (tp + 1e-6) / (tp + 0.27 * gap.sum(axes) + 0.73 * fn + 1e-6)).mean()

        return (
            diff.sum() / den + 0.01 * OLD(z1, z2, a, b, "union_pos", rng) + term(p, a) + term(q2, b)
        )
    raise ValueError(mode)


def install():
    if c.objective is not OLD:
        raise RuntimeError("duplicate installation")
    c.objective = additional
    q.FEASIBLE = q.FEASIBLE + NEW


def verify():
    torch.manual_seed(18)
    torch.set_num_threads(1)
    mx = 0.0
    batch = 4
    for _ in range(20):
        a, b = torch.rand(2, batch, 1, 43, 43) < 0.17
        x, y = (
            torch.randn(batch, 1, 43, 43, dtype=torch.float64, requires_grad=True) for k in range(2)
        )
        p = x.sigmoid()
        q2 = y.sigmoid()
        v = torch.stack((p, 1 - p))
        w = torch.stack((q2, 1 - q2))
        n = v.norm(dim=0) * w.norm(dim=0)
        sim = (v * w).sum(0)
        delta = -(sim / n).log()
        assert delta.min() >= -1e-12
        e = -sim.log() - (-0.5 * (v.square().sum(0).log() + w.square().sum(0).log()) + delta)
        e2 = p * (1 - q2) + q2 * (1 - p) - p * (1 - p) - q2 * (1 - q2) - (p - q2).square()
        assert e.abs().max() < 2.0e-12 and e2.abs().max() < 2.0e-12
        mx = max(mx, float(e.abs().max().detach()), float(e2.abs().max().detach()))
        for mode in NEW:
            loss = additional(x, y, a, b, mode, None)
            dx, dy = torch.autograd.grad(loss, (x, y), create_graph=True)
            assert torch.isfinite(loss) and torch.isfinite(dx).all() and torch.isfinite(dy).all()
            if mode == "union_self":
                assert torch.autograd.grad(dx.sum(), y, allow_unused=True)[0] is None
            if mode != "direct_kl":
                assert not dx[~a & b].any() and not dy[a & ~b].any()
        # Equality with the registered loss on coincident predictions off both insertions.
        z = torch.where((a | b), y, x)
        assert torch.allclose(
            independent(x, z, a, b), OLD(x, z, a, b, "union", None), atol=1.0e-12, rtol=1.0e-12
        )
    print("Value and derivative checks passed", mx)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        module = sys.argv.pop(1)
        if module not in ("retrospective", "generalize", "validate_feasible"):
            raise ValueError(module)
        install()
        runpy.run_module(module, run_name="__main__", alter_sys=True)
