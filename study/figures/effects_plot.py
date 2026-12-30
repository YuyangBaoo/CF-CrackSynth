"""Separate the repeated-view contrast, the start by bank contrast and the link controls."""

import math

import numpy as np
from common import (
    GOLDD,
    INK,
    MAJOR,
    MID,
    MIXED,
    NAVY,
    ORIG,
    REAL,
    RULE,
    SOFT,
    TEAL,
    WHITE,
    D,
    F,
    Plate,
    axis,
    ci,
    num,
    rows,
    sign,
    tnames,
)


def edits(p):
    r = {(m["branch"], m["arm"]): float(m["r1"]) * 100 for m in rows(ORIG / "edit/macro.csv")}
    p.panel(8, "a", "Change from repeating the unaltered image with a zero label")
    for x, z, c in ((134, "A", REAL), (301, "B", "#778C9B")):
        p.swatch(
            x,
            28,
            c,
            ("Real-only" if z == "A" else "Archived") + " start  (" + num(r[z, "repeat"]) + "%)",
            10.05,
        )
    sc = axis(p, 126, 457, 44, 155, [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6], digits=0)
    p.line(126, 155, 457, 155, MAJOR, 0.7)
    for i, (arm, title) in enumerate(
        [
            ("image_only", "Image only"),
            ("label_only", "Label only"),
            ("v6_unlinked", "Image and label"),
            ("v6", "Both with links"),
        ]
    ):
        y = 57.5 + 27.5 * i
        p.right(106, y, title, 10.4, INK, True)
        for j, (key, c) in enumerate([("A", REAL), ("B", "#778C9B")]):
            d = r[key, arm] - r[key, "repeat"]
            yy = y - 5.55 + 11.1 * j
            p.rect(min(sc(0), sc(d)), yy - 4.25, abs(sc(d) - sc(0)), 8.5, c)
            (p.right if d < 0 else p.text)(
                sc(d) + (-4 if d < 0 else 4), yy, sign(d), 9.45, TEAL if j == 0 else NAVY, True
            )
    p.center(288, 181, "Recall difference at 1% false-positive rate (percentage points)", 10.1)


def bank(p):
    # Reconstruct target means from paired fits so a compact checkout suffices.
    table = rows(ORIG / "mix/model.csv")
    q = {}
    for combo in ("AA", "MA", "AM", "MM"):
        for target in D:
            a, b = [
                {
                    (r["source"], r["seed"]): float(r["r1"])
                    for r in table
                    if r["target"] == target and r["comb"] == combo and r["arm"] == code
                }
                for code in ("v6", "H")
            ]
            assert len(a) == 12 and a.keys() == b.keys()
            q[combo, target] = 100 * math.fsum(a[k] - b[k] for k in a) / len(a)
    ref = ORIG / "mix/contrasts_target.csv"
    if ref.is_file():
        diff = {
            (r["comb"], r["target"]): 100 * float(r["r1"])
            for r in rows(ref)
            if r["first"] == "v6" and r["second"] == "H"
        }
        assert q.keys() == diff.keys() and all(abs(q[k] - diff[k]) < 1e-10 for k in q)
    for m in ["AA", "MA", "AM", "MM"]:
        q[m, "mean"] = np.mean([q[m, t] for t in D])
    p.center(252, 207, "Paired − Hard with each pair bank held fixed", 12.2, INK, True)
    p.key(122, 226, "o", REAL, "Real-only start", 10.2)
    p.key(248, 226, "d", MIXED, "Mixed start (50% synthetic)", 10.2)
    for i, t in enumerate([*D, "mean"]):
        p.text(2, 269 + i * 17.5, tnames.get(t, "Mean"), 10.25, INK, i == 5)
    for j, (code, title) in enumerate(
        [("A", "Bank from real-only starts"), ("M", "Bank from mixed starts")]
    ):
        off = 76 + 219 * j
        p.panel(247, "bc"[j], title, off, 206, 11.1)
        sc = axis(p, off + 4, off + 190, 260, 365, [-10, -5, 0, 5, 10, 15], digits=0)
        for i, t in enumerate([*D, "mean"]):
            y = 269 + i * 17.5
            left = q["M" + code, t]
            right = q["A" + code, t]
            assert -10 < left < 0 < right < 15
            p.line(sc(left), y, sc(right), y, MAJOR, 1.24)
            p.mark(sc(left), y, 3.15, MIXED, "d")
            p.mark(sc(right), y, 3.53, REAL)
            if i == 5:
                p.right(sc(left) - 7, y, sign(left), 9.35, GOLDD, True)
                p.text(sc(right) + 7, y, sign(right), 9.35, TEAL, True)
        p.line(off + 4, 365, off + 190, 365, MAJOR, 0.7)
    p.line(2, 347, 498, 347, RULE, 0.55)
    p.center(288, 391, "Recall difference at 1% false-positive rate (percentage points)", 10.1)


def partners(p):
    p.panel(418, "d", "Effect of adding the links and of matching the correct locations")
    p.key(41, 439, "o", TEAL, "Paired − Insert  (no links)", 10.15)
    p.key(239, 439, "s", NAVY, "Paired − Within  (mean over all assignments)", 10.15)
    compare = {}
    for s in "ABCD":
        name = {"C": "decision", "D": "planned"}.get(s, "paired")
        [r] = [
            r
            for r in rows(ORIG / s / (name + ".csv"))
            if r["first"] == "v6"
            and r["second"] == "v6_unlinked"
            and r.get("slice", "all") == "all"
        ]
        compare[s, 0] = r
    for r in rows(F / "correspondence.csv"):
        compare[r["series"], 1] = r
    assert len(compare) == 8
    p.text(2, 457, "Setting", 10.0, INK, True)
    p.right(93, 457, "Level", 9.85, INK, True)
    p.right(500, 457, "Estimate (interval)", 10.0, INK, True)
    ticks = [-0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2]
    sc = axis(p, 122, 344, 466, 590, ticks, place="bottom", digits=2)
    for i, (s, t) in enumerate(zip("ABCD", ["Real-only", "Archived", "CiF", "DeepCrack"])):
        y = 481.5 + 31 * i
        p.text(2, y, t, 10.0, INK, True)
        suff = "95" if i < 2 else "99"
        p.right(93, y, suff + "%", 9.55, MID)
        for j, (c, sym) in enumerate([(TEAL, "o"), (NAVY, "s")]):
            yy = y + (-7.05 if j == 0 else 7.05)
            z = compare[s, j]
            lo, hi = [float(z[k + suff]) * 100 for k in ("lo", "hi")]
            assert ticks[0] <= lo < hi <= ticks[-1]
            v = ci(p, sc, yy, z, c, sym, 3.15, 1.3, 2.65, suff=suff, edge=WHITE)
            digits = 4 if abs(v) < 0.005 else 3
            p.right(405, yy, sign(v, digits), 9.65, c, True)
            p.right(501, yy, "(" + num(lo, digits) + ", " + num(hi, digits) + ")", 9.6, INK)
        if i < 3:
            p.line(1, y + 15.5, 502, y + 15.5, RULE if i == 1 else SOFT, 0.59)
    p.line(122, 590, 344, 590, MAJOR, 0.7)
    p.center(252, 618, "Recall difference at 1% false-positive rate (percentage points)", 10.1)


def draw():
    p = Plate(4, 626, "Effects of the edit, training history and correspondence on recall")
    edits(p)
    bank(p)
    partners(p)
    p.finish()


if __name__ == "__main__":
    draw()
