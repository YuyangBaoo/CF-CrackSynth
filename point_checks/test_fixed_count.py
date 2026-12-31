"""Fixed-size example, full enumeration and per-stratum deletion checks."""

import argparse
import itertools
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from .audit import coefficient, quantize
from .fixed_count import audit, plan, predict
from .proposal import Locations, areas, cell_ids


def enumeration():
    """Three strata, two sites each. All choices of sample and true population."""
    prob = [[F(1, 4), F(3, 4)], [F(2, 3), F(1, 3)], [F(1, 2), F(1, 2)]]
    p = np.array([float(a) for b in prob for a in b])
    base = quantize(np.array([1, -2, 3, -4, 5, -6]))
    g = np.arange(6) // 2
    fail = []
    for value in itertools.product((0, 1), repeat=6):
        y = np.array(value)
        diff = dict()
        for index in itertools.product((0, 1), repeat=3):
            mass = prob[0][index[0]] * prob[1][index[1]] * prob[2][index[2]]
            ix = 2 * np.arange(3) + np.array(index)
            hidden = np.ones(6, dtype=bool)
            hidden[ix] = False
            loc = Locations((1, 6), ix, ix, p[ix], np.zeros(3))
            obs = y[ix]
            change = (2 * obs - 1) * (1 + ix)
            clean = quantize(base / 512.0 + change.sum() - change[g])
            naive = quantize(base / 512.0 + change.sum())
            for key, v, b in [("valid", clean, None), ("ordinary", naive, clean)]:
                record = audit(np.ones(6), base, v, loc, obs, b)
                for kind in ("miss", "gain"):
                    T = (coefficient(v, base, kind) * y * hidden).sum()
                    for name in ("estimate", "direct"):
                        i = (key, kind, name)
                        diff[i] = diff.get(i, 0.0) + float(mass) * (
                            record[kind + "_" + name] - T
                        )
        for i, z in diff.items():
            if i[0] == "valid":
                assert abs(z) < 1.0e-12, (value, i, z)
            else:
                fail.append(abs(z))
    assert max(fail) > 0.1
    print("64 label populations, 8 samples, 4 valid totals each. Counterexample", max(fail))


def design():
    rng = np.random.default_rng(3286)
    z = rng.normal(-3.0, 1.5, (5, 256, 256))
    for k in (2, 8, 32, 128):
        for shape in [(512, 512), (639, 801), (2000, 2000), (78, 128)]:
            group, loc = plan(shape, z, k, "grid")
            n = areas(shape)
            ix = group[n > 0]
            assert ix.min() == 0 and ix.max() == k - 1
            assert np.array_equal(group.ravel()[loc.cell], np.arange(k))
            assert len(loc.pixel) == k
            np.testing.assert_array_equal(cell_ids(shape, loc.pixel), loc.cell)
    print("16 fixed-size designs passed")


def omitted(folder, device):
    from .fit import restore, setup
    from .prediction import prepare_features

    setup(0)
    rng = np.random.default_rng(979)
    rgb = rng.integers(0, 256, (1, 256, 256, 3), np.uint8)
    z = rng.normal(-3, 2, (1, 5, 256, 256)).astype("float32")
    f = prepare_features(rgb, z, device)
    group, loc = plan((513, 887), z[0], 8, "ef")
    y = np.arange(8) % 2
    net = restore(folder, "learned", 0, device)
    base = predict(net, f, [loc], [y], [group], True)
    switched = 0
    for i in range(8):
        y2 = y.copy()
        y2[i] = 1 - y[i]
        other = predict(net, f, [loc], [y2], [group], True)
        for k, keep in [("stratum", group == i), ("twofold", group % 2 == i % 2)]:
            np.testing.assert_array_equal(base[k][0][keep], other[k][0][keep])
        switched += np.sum(
            (base["unrestricted"][0][group == i] >= 0)
            != (other["unrestricted"][0][group == i] >= 0)
        )
    assert switched > 0
    print("Deletion and reply flips passed. Unrestricted sign switches", switched)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fitted", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    enumeration()
    design()
    if args.fitted:
        omitted(args.fitted, args.device)
