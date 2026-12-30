"""Retrospective diagnostic controls preserving both core masks and every untouched marginal.
Arms study how much of the alignment cost can be achieved from marginal ranks alone.
No future evaluation data are read.
"""

import json, sys, runpy, itertools
import torch
import numpy as np
import paired_changes as c, contexts as ctx, clean_input, dependence as dep

MODES = ("union_order", "union_unseen", "union_tile")


def match(x, y, u, reverse=False):
    """Reorder y only inside u. Break score ties by row-major index."""
    with torch.no_grad():

        def order(z):
            return z.masked_fill(~u, torch.inf).flatten(1).argsort(dim=1, stable=True)

        first = order(x)
        second = order(-y if reverse else y)
        idx = torch.empty_like(first).scatter_(1, first, second)
    return torch.where(u, c.reindex(y, idx), y)


def revised(x, y, a, b, mode, rng, extent=None, safe=None):
    if mode not in MODES:
        return dep.robust(x, y, a, b, mode, rng, extent=extent, safe=safe)
    u = ~(a | b)
    if mode == "union_order":
        alt = match(x, y, u)
    else:
        ix = c.assignment(~u, rng, 16 if mode == "union_tile" else 0)
        alt = torch.where(u, c.reindex(y, ix), y)
    return c.union_loss(x, alt, a, b, "union", rng)


def verify():
    torch.manual_seed(30)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(1399)
    cases = 0
    ties = 0
    maxgap = 0
    for length in range(1, 7):
        for trial in range(6):
            x, y = torch.randn(2, 1, 1, 1, length + 3, dtype=torch.float64)
            if trial % 2:
                x = x.round()
                y = y.round()
            a = torch.zeros_like(x, dtype=torch.bool)
            b = a.clone()
            a[..., length:] = torch.tensor([1, 0, 1], dtype=torch.bool)
            b[..., length:] = torch.tensor([0, 1, 1], dtype=torch.bool)
            u = ~(a | b)
            low = match(x, y, u, False)
            high = match(x, y, u, True)
            assert torch.equal(low[~u], y[~u]) and torch.equal(high[~u], y[~u])

            def f(t):
                return float(c.union_loss(x, t, a, b, "union", None))

            lower = f(low)
            upper = f(high)
            minval = float("inf")
            maxval = -minval
            for perm in itertools.permutations(range(length)):
                v = y.clone()
                v[u] = y[u][list(perm)]
                val = f(v)
                minval = min(minval, val)
                maxval = max(maxval, val)
                ties += int(abs(val - lower) < 1.0e-12)
                cases += 1
            maxgap = max(maxgap, abs(lower - minval), abs(upper - maxval))
            assert maxgap < 1e-11
    for trial in range(12):
        x, y = torch.randn(2, 3, 1, 16, 32, dtype=torch.float64, requires_grad=True)
        a, b = (torch.rand(2, 3, 1, 16, 32) < 0.15).unbind()
        if trial == 0:
            a.fill_(True)
        if trial == 1:
            a.fill_(False)
            b.fill_(False)
        for mode in MODES:
            loss = revised(x, y, a, b, mode, generator)
            dx, dy = torch.autograd.grad(loss, (x, y), retain_graph=True)
            assert torch.isfinite(dx).all() and torch.isfinite(dy).all()
            assert not dx[~a & b].any() and not dy[~b & a].any()
        v = match(x, y, ~(a | b))
        for j in range(3):
            ix = ~(a[j] | b[j])
            assert torch.equal(y[j][ix].sort().values, v[j][ix].sort().values)
            assert torch.equal(y[j][~ix], v[j][~ix])
    print("verified", cases, "permutations", ties, "attaining minimum. Max endpoint error", maxgap)


def install():
    clean_input.use()
    ctx.FEASIBLE += dep.COUPLED + MODES
    c.objective = revised


if __name__ == "__main__":
    if len(sys.argv) == 1:
        verify()
    else:
        module = sys.argv.pop(1)
        if module != "retrospective":
            raise ValueError(module)
        install()
        runpy.run_module(module, run_name="__main__", alter_sys=True)
