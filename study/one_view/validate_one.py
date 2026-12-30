"""Analytic reduction and limits. No training photographs or annotations."""

import numpy as np, torch
from one_view import penalty, unary
from paired_changes import union_loss


def run():
    torch.manual_seed(2727)
    vals = np.linspace(0.001, 0.999, 907)
    p = vals[:, None]
    q = vals[None, :]
    own = lambda r: r * (1 - r)
    same = lambda s, t: s * t + (1 - s) * (1 - t)
    g = -np.log(same(p, q))
    h = -0.5 * np.log(same(p, p)) - 0.5 * np.log(same(q, q))
    assert np.all(g + 2.0e-15 >= h)
    i = p * (1 - q) + q * (1 - p)
    j = own(p) + own(q)
    np.testing.assert_allclose(i - j, (p - q) ** 2, atol=1e-15)
    print("envelopes", g.size, "min log gap", np.min(g - h), "min mass gap", np.min(i - j))

    # One possible point on U plus one known core of each type. In this example,
    # the substitution raises the sum of the two ratio losses, even before changing U.
    def pair(u, v, ta, tb):
        def T(t, c):
            return 1 - (t + 1e-6) / (t + 0.27 * c + 0.73 * (1.0 - t) + 1e-6)

        return T(ta, u * (1 - v)) + T(tb, v * (1 - u)) - T(ta, own(u)) - T(tb, own(v))

    neg = pair(0.8, 0.5, 0.02, 0.8)
    pos = pair(0.8, 0.5, 0.8, 0.02)
    assert neg < 0 < pos
    print("ratio gap (negative and positive)", neg, pos)
    best = 0
    ng = 0
    for n in [1, 8, 23]:
        for i in range(32):
            z = (5 * torch.randn(n, 1, 16, 16, dtype=torch.double)).requires_grad_(True)
            a = torch.rand_like(z) > i / 30
            p1 = union_loss(z, z, a, a, "union", None)
            p2 = penalty(z, a, "one_conf")
            aa = torch.autograd.grad(p1, z)[0]
            bb = torch.autograd.grad(p2, z)[0]
            err = max(float(abs(p1 - p2).detach()), float(abs(aa - bb).max()))
            best = max(best, err)
            ng += aa.numel()
            assert err < 1e-12
    print("single vs repeated identical view", ng, "gradient entries max error", best)


if __name__ == "__main__":
    run()
