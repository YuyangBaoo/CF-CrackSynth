"""Repeat a descriptive two-control check with the original random-address sampler.
The interval and point decisions use ONLY ranked counts and a single sample count.
Full masks supply the probability law and truth for this retrospective calculation only.
"""

import argparse
import json
import sys
from collections import defaultdict
from io import BytesIO
from pathlib import Path

import numpy as np
from contrast_check import AUDIT, read_archive, rows, write_csv


def quantify(root, z, panel, draw_sizes):
    import probe_stability as ps

    data = [
        v
        for v in rows(root / "audit_results/checked/full.csv")
        if v["panel"] == panel and v["test"] in ("direct", "confidence")
    ]
    assert len(data) == 30
    (n,) = {int(v["valid"]) for v in data}
    (b,) = {n - int(v["positives"]) for v in data}
    obs = json.loads((root / "audit_inputs" / panel / "manifest.json").read_bytes())
    sizes = [v["size"] for v in obs["rows"]]
    assert sum(h * w for h, w in sizes) == n and all(h % 256 == w % 256 == 0 for h, w in sizes)
    area = max(h * w // 65536 for h, w in sizes)
    dists = [ps.distribution(n, b, j) for j in draw_sizes]
    both = defaultdict(list)
    ordered = defaultdict(list)
    direct = defaultdict(list)
    primary = defaultdict(list)
    actual = []
    for fit in sorted({v["match"] for v in data}):
        base = "sealed/" + panel + "/" + fit + "/"
        record = json.loads(z.read(base + "result.json"))
        curves = {}
        state = {}
        signs = []
        for ctrl in ("direct", "confidence"):
            (row,) = [t for t in data if t["match"] == fit and t["test"] == ctrl]
            obj = record["comparisons"][ctrl]
            for k in ("first", "second"):
                stem = obj[k]
                if stem not in curves:
                    curves[stem] = ps.expand(BytesIO(z.read(base + stem + ".npz")))
                    ps.ensure(curves[stem], n)
            x, y = (curves[obj[k]] for k in ("first", "second"))
            delta = float(x.exact(b) - y.exact(b)) * 100 / (n - b)
            assert abs(delta - float(row["delta"])) < 1e-9 and delta != 0
            sign = int(np.sign(delta))
            signs.append(sign)
            out = ps.assess(curves, obj, b, area, dists)
            state[ctrl] = out
            for dist in dists:
                m = dist["n"]
                # Restore original orientation after ps.assess uses truth only to encode correctness.
                out[m]["actual_direction"] = out[m]["direction"] * sign
                if ctrl == "direct":
                    direct[m].append(out[m]["direction"])
                    primary[m].append((out[m]["right"], out[m]["right_hi"]))
        actual.append(min(signs))
        for m in draw_sizes:
            pd = state["direct"][m]["actual_direction"]
            pc = state["confidence"][m]["actual_direction"]
            both[m].append(np.minimum(pd, pc))
            ordered[m].append((pd == signs[0]) & (pc == signs[1]))
    assert len(actual) == 15
    truth = np.array(actual)[:, None]
    report = []
    for dist in dists:
        m = dist["n"]
        weights = dist["pmf"]

        def mass(x):
            return float(np.clip(weights @ x, 0.0, 1.0))

        verdict = np.stack(both[m])
        correct = verdict == truth
        lo, hi = (np.stack(col) for col in zip(*primary[m]))
        report.append(
            dict(
                panel=panel,
                draws=m,
                n=len(actual),
                both_expected_right=float(weights @ correct.sum(0)),
                both_all_right=mass(correct.all(0)),
                both_any_wrong=mass((verdict * truth < 0).any(0)),
                both_any_defer=mass((verdict == 0).any(0)),
                both_signs_all_right=mass(np.stack(ordered[m]).all(0)),
                PD_all_right=mass((np.stack(direct[m]) == 1).all(0)),
                PD_finer_min=mass(lo.all(0)),
                PD_finer_max=mass(hi.all(0)),
            )
        )
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.study.resolve()
    sys.path.insert(0, str(root))
    series = []
    with read_archive(root, args.archives / "restricted15.zip") as z:
        for panel in AUDIT:
            series += quantify(root, z, panel, (128, 512, 2048, 8192))
            print(panel, series[-2], flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out, "repeat_checks", series)


if __name__ == "__main__":
    main()
