"""Matched crack-specific adaptations of clean-to-paste consistency. No target annotations.
See Yap et al., WACV 2023, Eqs. (1)-(5). Use current weights without gradient on clean input.
Use the same source term, two synthetic views and segmentation model as the registered arms.
"""

import sys, math, json, runpy
import numpy as np
import torch, torch.nn.functional as F
import anchors, contexts as q, paired_changes as c
import material as m, scenes, intervention as it, additions

MODES = ("clean_bce", "clean_direct")
base_build = q.PairContext.build


def component(z, core, target, weight, mode):
    prob = z.sigmoid()
    residual = (prob - target) * (~core)
    background = residual.square().mean()
    if mode == "clean_direct":
        unary = anchors.seg(z, core)
    elif mode == "clean_bce":
        unary = F.binary_cross_entropy_with_logits(
            z, core.float(), pos_weight=z.new_tensor([weight])
        )
    else:
        raise ValueError(mode)
    return unary + background


class Teacher:
    def __init__(self, ctx, seed, mode):
        self.net = ctx.net
        clean = c.from_uint(ctx.rgb, ctx.view, True)
        self.rgb = m.image_tensor(clean, "cuda")
        self.order = it.epochs(64, 800, 70211 + seed).reshape(100, 8)
        self.calls = 0
        self.w = math.log(ctx.xy[1].size / int(ctx.xy[1].sum()))
        self.mode = mode
        self.name = c.digest(clean)

    def __call__(self, z1, z2, a, b, mode, rng, extent=None, safe=None):
        assert mode == self.mode and len(a) == 8 and self.calls < 100
        with torch.no_grad():
            source = self.rgb[self.order[self.calls]]
            clean = self.net(source).sigmoid()
        assert not clean.requires_grad
        self.calls += 1
        return component(z1, a, clean, self.w, mode) + component(z2, b, clean, self.w, mode)


def reference_build(ctx, arm, seed):
    if arm not in MODES:
        return base_build(ctx, arm, seed)
    teacher = Teacher(ctx, seed, arm)
    old = c.objective
    try:
        c.objective = teacher
        state, meta = base_build(ctx, arm, seed)
    finally:
        c.objective = old
    assert teacher.calls == 100
    meta["clean_control"] = dict(
        teacher="stop-gradient current model",
        extra_batches=teacher.calls,
        images=teacher.name,
        source_log_ratio=teacher.w,
    )
    return state, meta


def use():
    additions.install()
    q.FEASIBLE += MODES
    q.PairContext.build = reference_build


def test():
    torch.set_num_threads(1)
    torch.manual_seed(283)
    n = 0
    for mode in MODES:
        for i in range(10):
            z = torch.randn(3, 1, 17, 17, requires_grad=True)
            mask = torch.rand(3, 1, 17, 17) < 0.12
            clean = torch.rand(3, 1, 17, 17)
            value = component(z, mask, clean, 2.0, mode)
            y = (
                anchors.seg(z, mask)
                if mode == "clean_direct"
                else F.binary_cross_entropy_with_logits(
                    z, mask.float(), pos_weight=z.new_tensor([2.0])
                )
            )
            ref = y + (z.sigmoid()[~mask] - clean[~mask]).square().sum() / mask.numel()
            assert torch.allclose(value, ref, atol=1.0e-6)
            a = torch.autograd.grad(value, z)[0]
            b = torch.autograd.grad(ref, z)[0]
            assert torch.allclose(a, b, atol=1.0e-7)
            n += a.numel()
    print("Checked", n, "gradient entries")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        test()
    else:
        module = sys.argv.pop(1)
        if module not in ("generalize", "retrospective"):
            raise ValueError(module)
        use()
        runpy.run_module(module, run_name="__main__", alter_sys=True)
