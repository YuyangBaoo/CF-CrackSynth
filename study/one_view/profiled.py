"""Development after the fixed field analysis. Optimistic completion of inserted traces.
No change to the registered networks. Does not read any field set.
"""

from __future__ import annotations
import sys, runpy
import torch, torch.nn.functional as F
import contexts as q, paired_changes as c
import additions

SUPPORT = (
    "diag_full",
    "optimistic",
    "optimistic_sep",
    "optimistic_shuffle",
    "evidence",
    "evidence_sep",
    "evidence_shuffle",
    "diag_solo",
    "diag_total",
)
PREV = c.objective


def sums(x):
    return x.flatten(1).sum(1)


def point(z, a):
    return (F.softplus(-z) * a).sum() / a.sum().clamp_min(1)


def profile(p, a, q, b, joint=True, credit=True, return_witness=False):
    """Optimize Tversky over one hidden native bit per site or one per uncovered view.
    In the no-credit variant imputed native positives can change cost, never true-positive credit.
    """
    eps = 1e-6
    B = len(p)
    f = p.flatten(1)
    g = q.flatten(1)
    mask = a.flatten(1)
    other = b.flatten(1)
    alpha = 0.27
    beta = 0.73
    hits = sums(p * a + q * b)
    n = (sums(a) + sums(b)).to(p.dtype)
    if joint:
        support = (~mask).to(f.dtype) + (~other).to(f.dtype)
        value = f * (~mask) + g * (~other)
    else:
        support = torch.cat([~mask, ~other], 1).to(f.dtype)
        value = torch.cat([f, g], 1) * support
    if not credit:
        t = hits + alpha * sums(p * (~a) + q * (~b)) + beta * (n - hits)
        # Exact lower error, keeping known positives as the only credit.
        best = sums(torch.minimum(alpha * value, beta * (support - value)))
        d = hits + beta * (n - hits) + best
        index = alpha * value > beta * (support - value)
        score = (hits + eps) / (d + eps)
        if return_witness:
            return (
                score,
                index.detach(),
                support.detach(),
                value.detach(),
                (hits + eps).detach(),
                (t + eps).detach(),
            )
        return score
    den = alpha * (sums(p) + sums(q)) + beta * n + eps
    top = hits + eps
    # Dinkelbach updates from the all-unknown-negative completion. All endpoint decisions use the same binary completion for each hidden variable. Ties may use either legal class.
    with torch.no_grad():
        u = value.detach().double()
        w = support.detach().double()
        x = top.detach().double()
        y = den.detach().double()
        t = x / y
        for j in range(8):
            pick = u > beta * t[:, None] * w
            t = (x + sums(u * pick)) / (y + beta * sums(w * pick))
        gap = (x - t * y + sums(torch.relu(u - beta * t[:, None] * w))).abs()
        if torch.any(gap > 1e-8 * y):
            for j in range(24):
                pick = u > beta * t[:, None] * w
                t = (x + sums(u * pick)) / (y + beta * sums(w * pick))
            assert torch.all(
                (x - t * y + sums(torch.relu(u - beta * t[:, None] * w))).abs() <= 1e-8 * y
            )
    score = (top + sums(value * pick)) / (den + beta * sums(support * pick))
    if return_witness:
        return score, pick, support.detach(), value.detach(), top.detach(), den.detach()
    return score


def unary(z, a):
    p = z.sigmoid()
    u = (~a).float()
    log = -torch.logaddexp(2 * F.logsigmoid(z), 2 * F.logsigmoid(-z))
    agreement = (log * u).sum() / u.sum().clamp_min(1)
    hit = sums(p * a)
    err = sums(p * (1 - p) * u)
    miss = sums((1 - p) * a)
    upper = (1 - (hit + 1e-6) / (hit + 0.27 * err + 0.73 * miss + 1e-6)).mean()
    return 0.5 * agreement + 0.01 * point(z, a) + upper


def experiment(z1, z2, a, b, mode, rng, extent=None, safe=None):
    if mode not in SUPPORT:
        return PREV(z1, z2, a, b, mode, rng, extent=extent, safe=safe)
    if mode == "diag_full":
        return unary(z1, a) + unary(z2, b)
    if mode == "diag_solo":
        return 2 * unary(z1, a)
    if mode == "diag_total":
        return 2 * unary(torch.cat([z1, z2]), torch.cat([a, b]))
    if mode.endswith("_shuffle"):
        z2 = c.reindex(z2, c.assignment(b, rng))
    score = profile(
        z1.sigmoid(),
        a,
        z2.sigmoid(),
        b,
        joint=not mode.endswith("_sep"),
        credit=mode.startswith("optimistic"),
    )
    return 2 * (1 - score).mean() + 0.01 * (point(z1, a) + point(z2, b))


def check():
    import itertools

    torch.manual_seed(1935)
    torch.set_num_threads(1)
    best = 0
    paircount = 0
    n = 0
    for k in [1, 2, 3, 4, 5]:
        N = 10
        a, b = (
            torch.tensor(list(itertools.product((False, True), repeat=2 * k)))
            .view(-1, 2, k)
            .repeat(N, 1, 1)
            .unbind(1)
        )
        p, q = torch.rand(2, len(a), k, dtype=torch.float64)
        joint_scores = []
        for credit in [True, False]:
            pairs = []
            for joint in [True, False]:
                out, m, s, val, x, y = profile(p, a, q, b, joint, credit, True)
                high = torch.zeros_like(out)
                limit = 1 << (k if joint else 2 * k)
                # Independent brute-force construction of the two complete masks.
                dtype = p.dtype
                for start in range(0, limit, 64):
                    steps = torch.arange(start, min(limit, start + 64))[:, None, None]
                    bits = torch.arange(k)[None, None, :]
                    i = a | ((steps >> bits) & 1).bool()
                    j = b | ((steps >> (bits if joint else bits + k)) & 1).bool()
                    tq = p * i + q * j
                    if credit:
                        tt = tq.sum(-1)
                    else:
                        tt = (p * a + q * b).sum(-1)
                    errors = (
                        0.27 * (p * (~i) + q * (~j)) + 0.73 * ((1 - p) * i + (1 - q) * j)
                    ).sum(-1)
                    high = torch.maximum(high, ((tt + 1e-6) / (tt + errors + 1e-6)).amax(0))
                    n += len(steps) * len(out)
                best = max(best, float((high - out).abs().max()))
                assert torch.allclose(out, high, rtol=1e-10, atol=2e-13)
                pairs.append(out)
            joint, free = pairs
            assert torch.all(free >= joint - 1e-11)
            cut = 0.73 * joint[:, None] if credit else 0.73
            l = (p - cut) * (~a)
            r = (q - cut) * (~b)
            delta = sums(l.relu() + r.relu() - (l + r).relu())
            assert torch.allclose(
                delta, sums(torch.minimum(l.abs(), r.abs()) * ((l * r) < 0)), atol=1e-12
            )
            if credit:
                expect = x - joint * y + sums((val - 0.73 * joint[:, None] * s).relu())
            else:
                expect = x / joint - x / free
            assert torch.allclose(expect, delta, rtol=1e-9, atol=2e-10)
            paircount += len(joint)
    print(
        "verified",
        n,
        "binary completions",
        paircount,
        "paired gaps; maximum discrepancy",
        best,
        flush=True,
    )
    for credit in (True, False):
        aa = torch.tensor([[True, False, False, True]])
        bb = torch.tensor([[False, True, False, True]])
        for joint in (True, False):

            def fn(a, b):
                return profile(a.sigmoid(), aa, b.sigmoid(), bb, joint, credit)

            inputs = tuple(
                torch.randn_like(aa, dtype=torch.double, requires_grad=True) for _ in range(2)
            )
            assert torch.autograd.gradcheck(fn, inputs, eps=1e-6, atol=5e-6, rtol=1e-4)
    print("gradient audit passed")


c.objective = experiment
q.FEASIBLE += SUPPORT
if __name__ == "__main__":
    if len(sys.argv) == 1:
        check()
    else:
        runpy.run_module(sys.argv.pop(1), run_name="__main__", alter_sys=True)
