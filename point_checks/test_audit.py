"""Exercise the public numerical implementation on all outcomes of small designs."""

from itertools import product
from math import prod

import numpy as np

from .audit import coefficient, held_area, report
from .exact import brute
from .proposal import Locations, areas, cell_ids, choose, probability


def test_probabilities():
    gen = np.random.default_rng(407)
    for shape in [(19, 12), (1024, 512), (256, 256), (850, 600), (77, 97)]:
        a = areas(shape)
        idx = cell_ids(shape)
        assert a.sum() == prod(shape)
        assert np.array_equal(a.ravel(), np.bincount(idx.ravel(), minlength=a.size))
        for v in ["uniform", "within", "spread", "both"]:
            logits = gen.normal(0.0, 4.0, (5, 256, 256))
            logits[1:, 0, 2] = 12.0
            for n in (32, 128):
                q = probability(logits, a, n, v)
                assert abs(np.sum(q * a) - n) < 1.0e-8
                r = choose(shape, q, "demo")
                assert np.all(r.cell == idx.ravel()[r.pixel])
                assert len(np.unique(r.pixel)) == len(r.pi)
                assert held_area(a, r.cell).sum() + len(r.pi) == a.sum()
    extreme = np.full((5, 256, 256), -90.0)
    extreme[:, 2, 3] = np.arange(5) - 2
    q = probability(extreme, np.ones((256, 256), dtype=int), 128)
    assert 0.799 < q.max() <= 0.8


def trial(y, pi, frac, seed):
    # The artificial score tables interact through the entire set. No additivity required.
    n = len(y)
    rng = np.random.default_rng(seed)
    score = rng.integers(-3900, 3900, (2**n, n), dtype=np.int16)
    before = score[0].copy()
    err = np.zeros((2, 2, 3))
    total = 0.0
    for outcome in product([0, 1, 2] if frac else [0, 1], repeat=n):
        b = np.asarray(outcome)
        p = prod((1.0 - u, u * (1.0 - frac), u * frac)[flag] for flag, u in zip(b, pi))
        idx = np.flatnonzero(b)
        hidden = (b == 0).astype(np.int64)
        support = idx if not frac else np.flatnonzero(b == 2)
        addresses = np.left_shift(1, idx)
        M = sum(1 << i for i in support)
        z = score[M]
        one = score[M & ~addresses, idx]
        two = score[M & ~addresses[:, None] & ~addresses[None, :], idx[:, None]]
        loc = Locations((1, n), idx, idx, pi[idx], np.where(b[idx] == 1, 0.99, 0.01))
        result = report(
            hidden, before, z, loc, y[idx], one, None if frac else two, fraction=frac
        )
        for j, name in enumerate(("miss", "gain")):
            truth = np.sum(y * hidden * coefficient(z, before, name))
            v = {k[len(name) + 1 :]: a for k, a in result.items() if k.startswith(name + "_")}
            for h, prefix in enumerate(("", "direct_")):
                e = v["direct" if h else "estimate"] - truth
                err[j, h] += p * np.array(
                    [e, e * e, v[prefix + "diag"] + v[prefix + "interaction"]]
                )
        total += p
    np.testing.assert_allclose(total, 1.0, atol=1.0e-13)
    np.testing.assert_allclose(err[:, :, 0], 0.0, atol=2.0e-12)
    np.testing.assert_allclose(err[:, :, 1], err[:, :, 2], rtol=1.0e-11, atol=2.0e-12)


def test_report():
    for n in (2, 4, 5):
        y = np.array([1, 0, 0, 1, 0])[:n]
        pi = np.array([0.08, 0.12, 0.21, 0.38, 0.67])[:n]
        for frac in [0.0, 0.25, 0.5, 0.8]:
            for seed in range(3):
                trial(y, pi, frac, seed)


if __name__ == "__main__":
    test_probabilities()
    test_report()
    brute()
    print("Probability, observation, total and error checks passed")
