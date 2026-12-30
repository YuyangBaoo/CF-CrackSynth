"""Descriptive checks for Fig. 7. A photograph counts once per contrast.

These are post hoc summaries of already recorded decisions. They do not change
the first-sample primary analysis. No thresholds or model settings are fitted.
"""

import argparse
import csv
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path
from statistics import median

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = {"H": "Hard", "v6_unlinked": "Insert", "v6": "Paired"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def counts(records, diagnostics):
    root = diagnostics / "rep" / "stream"
    run = read(root / "run.json")
    plan = read(root / "plan.json")
    assert digest(root / "plan.json") == run["plan"]
    assert digest(diagnostics / "rep" / "action_stream.py") == plan["entry"]
    assert len(run["fits"]) == 45
    with (records / "analysis/C/model.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = {(r["source"], int(r["seed"]), r["arm"]): r for r in csv.DictReader(f)}
    indices = [(s, i) for s in plan["source"] for i in plan["seed"]]
    assert len(set(indices)) == len(indices) == 15
    ids = [r["meta"]["uid"] for r in read(records / "panelcache/ready.json")["items"]]
    assert len(set(ids)) == len(ids) == 480
    output = {}
    pos = neg = None
    for arm in METHODS:
        for s, i in indices:
            row = rows[s, i, arm]
            stem = s + "_" + str(i) + "_" + arm
            archive = root / (stem + ".npz")
            assert digest(archive) == run["fits"][archive.name]
            original = records / "panelresults" / (stem + ".stats.npz")
            with np.load(archive, allow_pickle=False) as z:
                assert z["ids"].tolist() == ids
                assert z["original"].item() == digest(original)
                assert z["model"].item() == row["model"]
                threshold = float(z["primary"].item())
                assert threshold == float(row["threshold"])
                p = z["truth"].sum(axis=(1, 2), dtype=np.int64)
                n = z["valid"].sum(axis=(1, 2), dtype=np.int64) - p
                if pos is None:
                    pos, neg = p, n
                assert np.array_equal(pos, p) and np.array_equal(neg, n)
                counts = z["counts"]
                cuts = list(z["thresholds"])
                for label, t in [("source", threshold), ("common_0.50", 0.5)]:
                    decisions = counts[:, cuts.index(t)]
                    assert decisions.shape == (480, 2)
                    assert np.all(decisions >= 0)
                    assert np.all(decisions[:, 0] <= p) and np.all(decisions[:, 1] <= n)
                    output.setdefault((arm, label), []).append(decisions)
            with np.load(original, allow_pickle=False) as source:
                check = np.column_stack((output[arm, "source"][-1], p, n))
                assert np.array_equal(check, source["operating"])
    assert pos.sum() == 195487002 and neg.sum() == 8769305638
    assert (pos > 0).sum() == 374 and (pos == 0).sum() == 106
    cases = read(diagnostics / "rep/data/cases.json")
    j = indices.index(("cracktree260", 0))
    for r in cases:
        i = ids.index(r["uid"])
        assert i == r["zero_index"]
        for k, m in enumerate(METHODS):
            assert output[m, "source"][j][i].tolist() == [r["tp"][k], r["fp"][k]]
    return pos, {k: np.stack(v, axis=0) for k, v in output.items()}


def dice(seq, p):
    # Average the 15 Dice coefficients, without pooling their predictions.
    return sum(Fraction(2 * int(t), int(t) + int(f) + int(p)) for t, f in seq) / len(
        seq
    )


def summarize(p, x, y):
    # Signs of equal-weight means use exact integer sums. Count each photo once.
    a = (x - y).sum(axis=0)
    tp, fp = a[p > 0].T
    negative = a[p == 0, 1]
    assert not np.any(a[p == 0, 0])
    d = [dice(x[:, i], p[i]) - dice(y[:, i], p[i]) for i in np.flatnonzero(p > 0)]
    v = {
        "positive": len(tp),
        "both_higher": int(((tp > 0) & (fp > 0)).sum()),
        "both_lower": int(((tp < 0) & (fp < 0)).sum()),
        "more_or_equal_tp_fewer_or_equal_fp_one_strict": int(
            ((tp >= 0) & (fp <= 0) & ((tp > 0) | (fp < 0))).sum()
        ),
        "fewer_or_equal_tp_more_or_equal_fp_one_strict": int(
            ((tp <= 0) & (fp >= 0) & ((tp < 0) | (fp > 0))).sum()
        ),
        "both_equal": int(((tp == 0) & (fp == 0)).sum()),
    }
    assert sum(list(v.values())[1:]) == len(tp)
    v.update(
        dice_higher=sum(z > 0 for z in d),
        dice_equal=sum(z == 0 for z in d),
        dice_lower=sum(z < 0 for z in d),
        median_dice_change_points=format(float(100 * median(d)), ".6f"),
        negative=len(negative),
        fp_higher_on_negative=int((negative > 0).sum()),
        fp_equal_on_negative=int((negative == 0).sum()),
        fp_lower_on_negative=int((negative < 0).sum()),
    )
    return v


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument(
        "--save",
        type=Path,
        help="Write a new CSV. The default checks the published one.",
    )
    args = parser.parse_args()
    p, decisions = counts(args.records, args.diagnostics)
    out = []
    for arm, ref in [("v6", "v6_unlinked"), ("v6", "H"), ("v6_unlinked", "H")]:
        for mode in ("source", "common_0.50"):
            v = summarize(p, decisions[arm, mode], decisions[ref, mode])
            out.append(dict(first=METHODS[arm], second=METHODS[ref], cutoff=mode, **v))
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=out[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(out)
    if args.save:
        with args.save.open("x", encoding="utf8", newline="") as f:
            f.write(buf.getvalue())
    else:
        assert buf.getvalue() == (HERE / "photo_counts.csv").read_text(encoding="utf8")
        print(
            "All six rows match the reference. Counts use 480 distinct photographs and 15 matched fits per method."
        )
    print(buf.getvalue().strip())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    main()
