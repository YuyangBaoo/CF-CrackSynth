"""Direction of an infinitesimal loss step in the *output logits*, not a parameter update.
Called on frozen predictions. Ground truth is used after differentiation only.
"""

from collections import Counter

import torch


def weight(p, q, a, u):
    axes = (1, 2, 3)
    t = (p * a).sum(axes, keepdim=True)
    miss = ((1 - p) * a).sum(axes, keepdim=True)
    extra = (p * (1 - q) * u).sum(axes, keepdim=True)
    den = t + 0.73 * miss + 0.27 * extra + 1e-6
    return (u.sum().double() / len(p)) * 0.27 * (t + 1e-6) / den.square()


def compare(x, y, a, b, u):
    p, q = x.sigmoid(), y.sigmoid()
    w, v = weight(p, q, a, u), weight(q, p, b, u)
    s = p * q + (-x).sigmoid() * (-y).sigmoid()
    assert s.min() > 0
    threshold = (1 + w * s) / (2 + (w + v) * s)
    n = u.sum().double().clamp_min(1)
    gp = p * (-x).sigmoid() / n * ((1 - 2 * q) / s + w * (1 - q) - v * q)
    h = p * p + (-x).sigmoid().square()
    gc = p * (-x).sigmoid() / n * (1 - 2 * p) * (h.reciprocal() + weight(p, p, a, u))
    assert ((gp[u].sign() == (threshold - q)[u].sign()) | (gp[u].abs() < 1e-16)).all()
    assert ((gc[u].sign() == (-x)[u].sign()) | (gc[u].abs() < 1e-16)).all()
    return q - threshold, gp, gc


def test_gradients(x, y, a, b, u, gx, gy, hx, hy):
    import additions as alt
    import paired_changes as edit

    x, y = x.detach().requires_grad_(), y.detach().requires_grad_()
    paired = edit.union_loss(x, y, a, b, "union", None)
    control = alt.independent(x, y, a, b)
    grad = [*torch.autograd.grad(paired, (x, y)), *torch.autograd.grad(control, (x, y))]
    err = []
    for formula, truth in zip((gx, gy, hx, hy), grad):
        z = (formula - truth)[u].abs().max().item()
        assert z < 2e-13, z
        assert ((formula[u] * truth[u] >= 0) | (truth[u].abs() < 1e-15)).all()
        err.append(z)
    return max(err)


def summarize(x, y, a, b, native, fringe, check=True):
    x, y = x.double(), y.double()
    assert x.shape == y.shape == a.shape == b.shape == native.shape == fringe.shape
    assert a.dtype == b.dtype == native.dtype == fringe.dtype == torch.bool
    u = ~(a | b)
    up, gx, hx = compare(x, y, a, b, u)
    vp, gy, hy = compare(y, x, b, a, u)
    error = test_gradients(x, y, a, b, u, gx, gy, hx, hy) if check else None
    # All comparisons are site-wise. A site is one aligned pair of predictions.
    c = Counter()
    for key, group in (("all", u), ("clear", u & ~fringe)):
        for lab, truth in (("crack", native), ("sound", ~native)):
            prefix = key + "/" + lab + "/"
            mask = group & truth
            p, q, h, k = x[mask], y[mask], up[mask], vp[mask]
            for what, condition in {
                "sites": p.isfinite(),
                "score_split": p * q < 0,
                "both_high": (p > 0) & (q > 0),
                "both_low": (p < 0) & (q < 0),
                "score_ties": (p == 0) | (q == 0),
                "pair_both_up": (h > 0) & (k > 0),
                "pair_both_down": (h < 0) & (k < 0),
                "pair_split": h * k < 0,
                "pair_ties": (h == 0) | (k == 0),
                "change_any": ((p * h < 0) | (q * k < 0)),
                "change_one": (p * h < 0) ^ (q * k < 0),
                "change_both": (p * h < 0) & (q * k < 0),
                "up_instead": (p < 0) & (h > 0),
                "other_up_instead": (q < 0) & (k > 0),
                "down_instead": (p > 0) & (h < 0),
                "other_down_instead": (q > 0) & (k < 0),
                "log_differs": (q * h < 0) | (p * k < 0),
                "split_swap": (p * q < 0) & (p * h < 0) & (q * k < 0),
            }.items():
                c[prefix + what] = int(condition.sum())
            # Magnitude matters as well as sign. Same-direction gradients need not be equal.
            g1, g2 = (v[mask] for v in (gx, gy))
            c1, c2 = (v[mask] for v in (hx, hy))
            c[prefix + "pair_abs"] = float((g1.abs() + g2.abs()).sum())
            c[prefix + "control_abs"] = float((c1.abs() + c2.abs()).sum())
            c[prefix + "abs_difference"] = float(((g1 - c1).abs() + (g2 - c2).abs()).sum())
            c[prefix + "split_pair_abs"] = float(((g1.abs() + g2.abs()) * (p * q < 0)).sum())
    return dict(c), error
