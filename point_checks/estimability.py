"""Finite error bound and a neural decision witness. No field data are read."""

import argparse
from fractions import Fraction
from itertools import product
from math import comb
from pathlib import Path


def bias_bound(rule):
    """rule[r]=1 when the uninspected site is left unmarked for r positive replies."""
    k = len(rule) - 1
    return Fraction(
        abs(sum((-1) ** r * comb(k, r) * a for r, a in enumerate(rule))), 2 ** (k + 1)
    )


def enumerate_worlds(rule):
    """Evaluate the contrast independently over all binary populations and all omissions."""
    n = len(rule)
    gap = Fraction()
    for labels in product((0, 1), repeat=n):
        mean = sum(y * rule[sum(labels) - y] for y in labels)
        gap += (-1) ** sum(labels) * Fraction(mean, n * 2**n)
    assert abs(gap) == bias_bound(rule)


def best_sequence(rule):
    """Uniformly hide one site. Construct a count-based minimax estimator.

    E[estimate | m positives in population] =
    (n-m)/n * z_m + m/n * z_(m-1).
    Remove the alternating component of the target, then solve for z.
    """
    n = len(rule)
    target = [Fraction()] + [Fraction(i * rule[i - 1], n) for i in range(1, n + 1)]
    c = sum((-1) ** i * comb(n, i) * v for i, v in enumerate(target)) / 2**n
    assert abs(c) == bias_bound(rule)
    z = []
    for i, f in enumerate(target[:-1]):
        z.append((n * (f - (-1) ** i * c) - (i * z[-1] if i else 0)) / (n - i))
    for i, f in enumerate(target):
        current = (Fraction(n - i, n) * z[i] if i < n else 0) + (
            Fraction(i, n) * z[i - 1] if i else 0
        )
        assert current - f == -((-1) ** i) * c
    return z


def exhaustive():
    assert best_sequence([1, 0]) == [Fraction(1, 4)] * 2
    tests = 0
    for k in range(1, 9):
        for t in range(1, k + 1):
            g = [int(j < t) for j in range(k + 1)]
            assert bias_bound(g) == Fraction(comb(k - 1, t - 1), 2 ** (k + 1))
            enumerate_worlds(g)
            best_sequence(g)
            tests += 1
    for k in range(1, 6):
        for g in product([0, 1], repeat=k + 1):
            enumerate_worlds(g)
            best_sequence(g)
            tests += 1
    print("Direct enumeration and attainable bias bounds", tests)


def witness(folder):
    """A neutral image, five uninformative score fields and fixed correction weights.

    Test adjacent grid locations in the two-site example. Larger theoretical
    examples place k+1 distinct eligible native pixels inside one map cell.
    """
    import torch

    from .design import SEEDS
    from .fit import restore, setup
    from .network import features

    setup(0)
    rgb = torch.full((1, 3, 256, 256), 0.5)
    z = torch.zeros((1, 5, 256, 256))
    raw = features(rgb, z)
    assert torch.equal(raw[:, :, 128, 128], raw[:, :, 128, 129])
    feature = raw[:, :, 128, 128][:, None]
    out = []
    with torch.no_grad():
        for seed in SEEDS:
            net = restore(folder, "learned", seed, "cpu")
            for k in (1, 8, 32, 128):
                positives = torch.arange(k)[None] < torch.arange(k + 1)[:, None]
                q = feature.expand(k + 1, -1, -1)
                d = torch.full((k + 1, 1, k), float(k == 1))
                r = net(
                    q, q.expand(-1, k, -1), d, positives.float(), torch.ones_like(positives)
                )[:, 0]
                rule = (r < 0).int().tolist()
                threshold = sum(rule)
                assert 0 < threshold <= k and rule == [int(i < threshold) for i in range(k + 1)]
                assert r.abs().min() > 0
                value = bias_bound(rule)
                assert value == Fraction(comb(k - 1, threshold - 1), 2 ** (k + 1))
                best_sequence(rule)
                out.append(
                    dict(
                        seed=seed,
                        checks=k,
                        first_marked=threshold,
                        min_abs_logit=float(r.abs().min()),
                        logit_all_negative=float(r[0]),
                        logit_all_positive=float(r[-1]),
                        exact=str(value),
                        worst_bias=float(value),
                    )
                )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fitted", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    exhaustive()
    if a.fitted:
        items = witness(a.fitted)
        for v in items:
            print(v["seed"], v["checks"], v["first_marked"], v["worst_bias"])
        if a.output:
            from .files import save

            save(a.output, items)
