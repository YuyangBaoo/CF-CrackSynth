"""Post hoc sensitivity to resampling uniform addresses within two fixed surveys.

Only for auditing completed experiments. The binomial law here uses the complete
reference count. None of these computations are inputs to a model or decision.
"""

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binom

from extract_release import verify

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / d) for d in ("audit_protocol", "one_view")]
from rank_envelope import probe_interval, bounds, verdict
from survey_pair import expand, ensure

DRAWS = (128, 512, 2048, 8192)


def read(file):
    with (HERE / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def distribution(N, B, n):
    # Use every possible draw count, including zero and n. A single count
    # is shared across the fixed fits. No independence between fits is assumed.
    k = np.arange(n + 1, dtype=np.int64)
    pmf = binom.pmf(k, n, B / N)
    assert abs(pmf.sum() - 1) < 2e-11
    lo, hi = np.array([probe_interval(N, int(x), n) for x in k], np.int64).T
    point = np.rint(N * k / n).astype(np.int64)
    return dict(n=n, k=k, pmf=pmf / pmf.sum(), lo=lo, hi=hi, point=point)


def signed_limits(a, b, z):
    # Integer lower and upper bounds on the signed hit difference in
    # millionths of a hit. Its sign is also the sign of the recall difference.
    al, ah = a.hit_limits(z)
    bl, bh = b.hit_limits(z)
    return al - bh, ah - bl


class Sign:
    """Locate witnesses in all candidate count intervals, without looping over pixels."""

    def __init__(self, a, b, l, h):
        self.a, self.b = a, b
        z = np.unique(np.r_[l, h, a.changes(l, h), b.changes(l, h)])
        groups = [[] for _ in range(4)]
        for i in range(0, len(z), 200000):
            s = z[i:i + 200000]
            lo, hi = signed_limits(a, b, s)
            for v, test in zip(groups, (lo <= 2, hi >= -2, hi <= 0, lo >= 0)):
                v.append(s[test])
        self.bad = [np.concatenate(v) for v in groups]

    def query(self, l, h):
        # Ignoring interior knots would miss jumps across all-positive levels.
        # Between adjacent knots each difference is affine in b. A two-unit
        # margin absorbs the original code's outward hit rounding on subintervals.
        def outside(s):
            return np.searchsorted(s, h, side="right") == np.searchsorted(s, l)

        x, y = signed_limits(self.a, self.b, l)
        u, v = signed_limits(self.a, self.b, h)
        pos = (x > 2) & (u > 2) & outside(self.bad[0])
        neg = (y < -2) & (v < -2) & outside(self.bad[1])
        possible_pos = (y > 0) & (v > 0) & outside(self.bad[2])
        possible_neg = (x < 0) & (u < 0) & outside(self.bad[3])
        return pos, neg, possible_pos, possible_neg


def point_differences(a, b, z, N):
    # Float64 sufficient for ranking. Handle equality and cancellation in
    # the numerator with rational arithmetic. Report values on a 1e-10
    # percentage-point grid when sorting the equal-number comparison.
    def interp(c):
        t, u, v, w = c.section(z)
        return t + u * (v / w)

    dif = interp(a) - interp(b)
    for j in np.flatnonzero(np.abs(dif) < 1e-5):
        dif[j] = float(a.exact(int(z[j])) - b.exact(int(z[j])))
    return (100 * dif) / (N - z)


def fixed_prefix(a, b, sign, l, h, point, N, true_sign):
    # Same information for all three controls. Use only the prefix counts
    # and k, ignoring which sample cells overlapped a prefix. The curves
    # are ordered so a positive result is correct. No truth enters sorting.
    pos, neg, may_pos, may_neg = sign.query(l, h)
    active = (l <= h)
    decision = (pos.astype(int) - neg.astype(int)) * active
    for j in np.flatnonzero(active & ((pos != may_pos) | (neg != may_neg))):
        decision[j] = verdict(bounds(a, b, N, int(l[j]), int(h[j])))
    estimated = point_differences(a, b, point, N)
    # A tied point estimate retains the second model by convention.
    direction = np.where(estimated == 0, -true_sign, np.sign(estimated)).astype(int)
    return dict(direction=decision, gap=np.abs(estimated), point=direction)


def assess(curves, record, B, area, dist):
    N = record["N"]
    a, b = (curves[record[x]] for x in ("first", "second"))
    truth = a.exact(B) - b.exact(B)
    assert truth != 0
    # Positive means the result agrees with the sign from all masks.
    if truth < 0:
        a, b = b, a
    tail = record["tail"]
    base_lo = max(1, tail["known_neg"])
    base_hi = min(N - 1, N - tail["known_pos"])
    assert base_lo <= B <= base_hi
    sign = Sign(a, b, base_lo, base_hi)
    result = {}
    for d in dist:
        n, k = d["n"], d["k"]
        # Even with no overlap, a new address can add at most area - 1
        # other pixels plus its own label. Here area is
        # the maximum native-pixel count of one score cell.
        tight_lo = np.minimum(B, base_lo + (area - 1) * n + k)
        tight_hi = np.maximum(B, base_hi - area * n + k)
        outer_l = np.maximum(base_lo, d["lo"])
        outer_h = np.minimum(base_hi, d["hi"])
        inner_l = np.maximum(tight_lo, d["lo"])
        inner_h = np.minimum(tight_hi, d["hi"])
        inner = inner_l <= inner_h
        outer = outer_l <= outer_h
        correct, wrong, _, _ = sign.query(outer_l, outer_h)
        _, _, maybe_correct, maybe_wrong = sign.query(inner_l, inner_h)
        certain = inner & correct
        missed = inner & wrong
        may_pass = outer & (~inner | maybe_correct)
        may_miss = outer & (~inner | maybe_wrong)
        # The registered point estimate clips to the actual feasible interval.
        # Bound every clipped value, without assuming any particular overlaps.
        pl = np.clip(d["point"], base_lo, tight_hi)
        ph = np.clip(d["point"], tight_lo, base_hi)
        assert (pl <= ph).all()
        pg, pw, _, _ = sign.query(pl, ph)
        assert (certain <= may_pass).all() and (missed <= may_miss).all()
        assert not (certain & may_miss).any() and not (missed & may_pass).any()
        assert tail["area"] + n * area <= 0.05 * N
        control = fixed_prefix(a, b, sign, outer_l, outer_h,
                               np.clip(d["point"], base_lo, base_hi), N,
                               1 if truth > 0 else -1)
        result[n] = dict(right=certain, right_hi=may_pass, wrong=missed,
                         wrong_hi=may_miss, point_right=pg, point_wrong=pw, **control)
    return result


def summarize(panel, group, n, data, dist, B):
    def stack(key):
        return np.stack([r[n][key] for r in data])

    arrays = {k: stack(k).sum(0) for k in ("right", "right_hi", "wrong", "wrong_hi",
                                              "point_right", "point_wrong")}
    p = dist["pmf"]

    def mass(indicator):
        return min(float(p @ indicator), 1.0)

    m = len(data)
    decision, point = stack("direction"), stack("point")
    # Tie breaking is the lexical match/test order shared by both controls.
    order = (-np.round(stack("gap"), 10)).argsort(axis=0, kind="stable")
    answered = (decision != 0).sum(0)
    matched = order.argsort(axis=0) < answered
    assert np.array_equal(matched.sum(0), answered)
    assert np.all(np.isin(point, (-1, 1)))
    coverage = (dist["lo"] <= B) & (B <= dist["hi"])
    return dict(survey=panel, family=group, pairs=m, draws=n,
                count_coverage=mass(coverage),
                all_correct_lower=mass(arrays["right"] == m),
                all_correct_upper=mass(arrays["right_hi"] == m),
                mean_correct_lower=float(p @ arrays["right"]),
                mean_correct_upper=float(p @ arrays["right_hi"]),
                any_wrong_lower=mass(arrays["wrong"] > 0),
                any_wrong_upper=mass(arrays["wrong_hi"] > 0),
                point_all_correct_lower=mass(arrays["point_right"] == m),
                point_any_wrong_lower=mass(arrays["point_wrong"] > 0),
                point_any_wrong_upper=mass(arrays["point_right"] < m),
                joint_count_and_all_lower=mass(coverage & (arrays["right"] == m)),
                joint_count_and_80pct_lower=mass(coverage & (arrays["right"] * 5 >= m * 4)),
                fixed_expected_answers=float(p @ answered),
                fixed_expected_correct=float(p @ (decision > 0).sum(0)),
                fixed_all_correct=mass((decision > 0).all(0)),
                fixed_any_wrong=mass((decision < 0).any(0)),
                fixed_point_any_wrong=mass((point < 0).any(0)),
                fixed_matched_any_wrong=mass(((point < 0) & matched).any(0)),
                fixed_matched_correct=float(p @ ((point > 0) & matched).sum(0)),
                fixed_any_zero_taken=mass(((stack("gap") == 0) & matched).any(0)))


def survey(z, panel, primary_only=False):
    manifest = json.loads((HERE / f"audit_inputs/{panel}/manifest.json").read_bytes())
    sizes = [r["size"] for r in manifest["rows"]]
    assert all(h % 256 == w % 256 == 0 for h, w in sizes)
    N = sum(h * w for h, w in sizes)
    area = max(h * w // 65536 for h, w in sizes)
    rows = [r for r in read("audit_results/checked/full.csv") if r["panel"] == panel]
    assert len(rows) == 90 and all(int(r["valid"]) == N for r in rows)
    (B,) = {N - int(r["positives"]) for r in rows}
    dist = [distribution(N, B, n) for n in DRAWS]
    primary, all_pairs = [], []
    for key in sorted({r["match"] for r in rows}):
        where = "sealed/" + panel + "/" + key + "/"
        info = json.loads(z.read(where + "result.json"))
        curves = {}
        current = sorted((r for r in rows if r["match"] == key), key=lambda r: r["test"])
        for row in current:
            if primary_only and row["test"] != "direct":
                continue
            record = info["comparisons"][row["test"]]
            assert record["N"] == N
            for name in ("first", "second"):
                stem = record[name]
                if stem not in curves:
                    curves[stem] = expand(io.BytesIO(z.read(where + stem + ".npz")))
                    ensure(curves[stem], N)
            a, b = (curves[record[x]] for x in ("first", "second"))
            full = float(a.exact(B) - b.exact(B)) * 100 / (N - B)
            assert abs(full - float(row["delta"])) < 1e-9
            assert np.sign(full) == int(row["reference"])
            out = assess(curves, record, B, area, dist)
            i = int(row["neg_sample"])
            for col, ok in (("right", "correct"), ("wrong", "error")):
                assert int(out[2048][col][i]) <= int(row[ok]) <= int(out[2048][col + "_hi"][i])
            if row["test"] == "direct":
                primary.append(out)
            all_pairs.append(out)
        print(panel, key, "checked", flush=True)
    assert len(primary) == 15
    groups = [("primary", primary)]
    if not primary_only:
        assert len(all_pairs) == 90
        groups.append(("all", all_pairs))
    return [summarize(panel, group, d["n"], data, d, B) for group, data in groups for d in dist]


def main():
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="restricted15.zip")
    parser.add_argument("--primary", action="store_true", help="Only the 15 Paired vs Direct comparisons per survey.")
    parser.add_argument("--output", type=Path, help="New CSV file for local review.")
    args = parser.parse_args()
    expected, = [r["sha256"] for r in read("archives.csv") if r["file"] == "restricted15.zip"]
    verify(args.archive, expected)
    with ZipFile(args.archive) as z:
        rows = [r for panel in ("tunnel", "sz") for r in survey(z, panel, args.primary)]
    for row in rows:
        print(row["survey"], row["family"], row["draws"],
              "all correct", round(row["all_correct_lower"], 7), round(row["all_correct_upper"], 7),
              "any wrong upper", round(row["any_wrong_upper"], 7),
              "plug-in any wrong lower", round(row["point_any_wrong_lower"], 7))
    reference = HERE / "redraws.csv"
    if reference.is_file():
        lookup = {(d["survey"], d["family"], int(d["draws"])): d for d in read(reference)}
        for r in rows:
            expected = lookup[r["survey"], r["family"], r["draws"]]
            assert expected.keys() == r.keys()
            assert all(abs(float(expected[k]) - v) < 2e-9 for k, v in r.items()
                       if k not in ("survey", "family"))
        print("Verified", len(rows), "rows of redraws.csv")
    if args.output:
        with args.output.open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            for r in rows:
                writer.writerow({k: (format(v, ".13g") if isinstance(v, float) else v)
                                 for k, v in r.items()})


if __name__ == "__main__":
    main()
