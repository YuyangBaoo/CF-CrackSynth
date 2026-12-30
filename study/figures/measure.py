"""Regenerate two numerical illustrations. Input arrays stay with the reader."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def avg(x, y):
    return float(np.mean(np.abs(x - y)))


def summary(diag, models, records, pairs=None):
    sys.path.insert(0, str(diag / "rep"))
    from example_models import checked_models, predict, state_key
    from identity_check import real
    from view_profiles import check, measured

    base = check()
    path = Path(pairs).resolve() if pairs is not None else diag / "cases"
    for j in (15, 50):
        assert measured(path, j) == base[str(j)]
    with np.load(path / "15/training_arrays.npz", allow_pickle=False) as d:
        a, b = d["images"][:2]
        on = d["core"]
        support = d["support"]
        tile = np.load(path / "15/original.npy", allow_pickle=False)
        assert tile.shape == (490, 653, 3)
        y, x = np.where(support)
        assert np.all(4 * x + 2 >= 653) and np.all(4 * y + 2 >= 490)
        corner = tile[-1, -1]
        assert np.all(a[support] == corner) and np.all(d["placement"][support])
        q = on.reshape(8, 32, 8, 32).sum(axis=(1, 3))
        assert q.sum() == 292 and support.sum() == 1420
        geom = {
            "bins": q.tolist(),
            "original_corner": corner.tolist(),
            "before": float(a[on].mean()),
            "after": float(b[on].mean()),
            "min_xy": [int(x.min()), int(y.min())],
            "max_xy": [int(x.max()), int(y.max())],
        }
    with np.load(path / "50/training_arrays.npz", allow_pickle=False) as d:
        m = checked_models(models, records)["Insert"]
        q, p = predict(d["images"][:2], m, "cpu")
        g = d["placement"] & ~d["support"]
        assert g.sum() == 59720
        ix = np.flatnonzero(g)
        # Use the two extrema of the native score, not of the change.
        j = ix[[q[g].argmin(), q[g].argmax()]]
        u = q.ravel()[j].astype("float64")
        v = p.ravel()[j].astype("float64")
        aligned = avg(u, v)
        cross = avg(u, v[::-1])
        n, area, random, observed, err = real(q[g], p[g], False)
        assert n == 59720 and err < 1e-10
        assert np.isclose((aligned + cross) / 2, np.mean(abs(u[:, None] - v[None, :])))
        example = {
            "state": state_key(m),
            "xy": [[int(a % 256), int(a // 256)] for a in j],
            "q": u.tolist(),
            "p": v.tolist(),
            "aligned": aligned,
            "crossed": cross,
            "mean": (aligned + cross) / 2,
            "n": n,
            "observed": observed,
            "expected": random,
            "integral": area,
        }
    return {"extrema": example, "corner": geom}


def main():
    a = argparse.ArgumentParser()
    for k in ("diagnostics", "example_models", "records"):
        a.add_argument(k, type=Path)
    a.add_argument("--save", type=Path)
    a.add_argument(
        "--pairs", type=Path, help="Directory containing the two full pair folders, 15 and 50"
    )
    args = a.parse_args()
    res = summary(
        args.diagnostics.resolve(),
        args.example_models.resolve(),
        args.records.resolve(),
        args.pairs,
    )
    print(json.dumps(res, ensure_ascii=False))
    if args.save:
        with args.save.open("x", encoding="utf8") as f:
            json.dump(res, f, indent=2)
    else:
        stored = json.loads(Path(__file__).with_name("readouts.json").read_text(encoding="utf8"))
        assert res["corner"] == stored["corner"]
        for k, v in res["extrema"].items():
            if k in ("state", "xy", "n"):
                assert stored["extrema"][k] == v, k
            else:
                np.testing.assert_allclose(v, stored["extrema"][k], atol=5e-6, rtol=5e-6)
        print("Verified example on this CPU within numerical tolerance.")


if __name__ == "__main__":
    main()
