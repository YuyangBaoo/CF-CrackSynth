"""Show an actual screen, pooled overlap rates and the cutoff crossover on CiF."""

import numpy as np
from common import (
    DARK,
    GOLD,
    GOLDD,
    HOT,
    INK,
    MAJOR,
    MID,
    NAVY,
    RULE,
    TEAL,
    WHITE,
    B,
    D,
    F,
    Plate,
    S,
    axis,
    choose,
    find,
    gridcolor,
    num,
    pixels,
    read,
    rows,
    sign,
)

VBG = "#A4D6D8"
ERR = "#F17822"
CUT = GOLD


def screen(p):
    with np.load(B / "cases/audit_crop.npz") as d:
        raw = d["raw"]
        g = (d["ref"] & 7) > 0
        eligible = d["v"][0]
    z = np.count_nonzero(eligible & g)
    assert z == 1062 and g.sum() == 2226 and eligible.sum() == 55031
    group = read(S / "panelresults/teachers.json")
    assert len(group) == 2400
    sample = choose(group, source=D[0], uid="cif/330")
    assert [sample[k] for k in ["YV", "Y", "V"]] == [z, g.sum(), eligible.sum()]
    a = gridcolor(eligible, VBG, DARK)
    a[g & ~eligible] = pixels(WHITE)
    a[g & eligible] = pixels(ERR)
    p.center(252, 9, "CrackTree260 teacher on a fixed audit window from CiF 330", 12.35, INK, True)
    for i, (label, ar) in enumerate(
        [
            ("Photograph", raw),
            ("Crack label", gridcolor(g, WHITE, DARK)),
            ("Teacher eligibility", a),
        ]
    ):
        x = 2 + i * 172.5
        L = 155
        p.panel(31, "abc"[i], label, x, L, 11.15)
        if i:
            p.gridmap(ar, x, 44, L, edge=RULE)
        else:
            p.img(ar, x, 44, L, frame=RULE)
    for x, c, lab in [
        (2, DARK, "Other, excluded"),
        (90, VBG, "Other, eligible"),
        (171, WHITE, "Label, excluded"),
        (301, ERR, "Label, eligible for negative loss"),
    ]:
        p.swatch(x, 213, c, lab, 10.2, MAJOR if c == WHITE else None)
    p.panel(241, "d", "Two rates from the same overlap")
    p.text(2, 263, "Denominator", 10.45, INK, True)
    p.right(190, 263, "Overlap / total pixels", 10.2, INK, True)
    p.center(327, 262, "Fraction of the indicated set (%)", 10.25, INK, True)
    sc = axis(p, 212, 443, 276, 378, [0, 25, 50, 75, 100], digits=0)
    p.line(212, 378, 443, 378, MAJOR, 0.7)
    totals = tuple(sum(r[k] for r in group) for k in ("YV", "Y", "V"))
    for i, (name, n) in enumerate([("CiF 330", (z, g.sum(), eligible.sum())), ("Pooled", totals)]):
        y = 299 + i * 54
        p.text(2, y, name, 10.55, INK, True)
        for j, (lab, val, c) in enumerate([("Labeled", n[1], HOT), ("Eligible", n[2], TEAL)]):
            yc = y - 10 + 20 * j
            v = 100 * n[0] / val
            p.text(47, yc, lab, 10.0, c, True)
            p.right(190, yc, f"{n[0]:,} / {val:,}", 9.65, INK)
            p.rect(sc(0), yc - 5.6, sc(v) - sc(0), 11.2, c)
            p.text(sc(v) + 5, yc, num(v) + "%", 10.05, c, True)
        if not i:
            p.line(2, y + 27, 502, y + 27, RULE, 0.6)
    p.center(
        252, 406, "Pooled rates sum pixel counts across 480 windows and five teachers.", 10.3, MID
    )


def threshold(p):
    p.center(252, 436, "Source cutoff analysis on the same 480 photographs", 12.25, INK, True)
    p.swatch(26, 458, TEAL, "Scores", 10.1)
    p.swatch(111, 458, CUT, "Cutoff", 10.1)
    p.key(201, 458, "d", INK, "Total at source cutoffs", 10.1)
    p.mark(359, 458, 3.45, WHITE, "o", NAVY, 1.33)
    p.text(368, 458, "Both cutoffs at 0.50", 10.1)
    rec = rows(F / "threshold.csv")
    for i, (arm, title, ticks) in enumerate(
        [
            ("H", "Paired − Hard", [-0.2, 0, 0.2, 0.4, 0.6]),
            ("v6_unlinked", "Paired − Insert", [-0.01, 0, 0.01, 0.02, 0.03, 0.04]),
        ]
    ):
        x = 2 + i * 259
        p.panel(482, "ef"[i], title, x, 241, 11.5)
        sc = axis(p, x + 47, x + 225, 497, 583, ticks, digits=2 if i else 1)
        p.line(x + 47, 583, x + 225, 583, MAJOR, 0.7)
        for j, (metric, tag) in enumerate([("r", "Recall"), ("fpr", "FPR")]):
            y = 518 + 44 * j
            r = choose(rec, first="v6", second=arm, metric=metric)
            v = 100 * (float(find("C", arm="v6")[metric]) - float(find("C", arm=arm)[metric]))
            a, b, t, fixed = [
                100 * float(r[k]) for k in ("score", "cutoff", "observed", "common_half")
            ]
            assert abs(a + b - t) < 1e-10 and abs(v - t) < 1e-9 and int(r["n"]) == 15
            assert ticks[0] <= min(a, b, t, fixed) <= max(a, b, t, fixed) <= ticks[-1]
            p.text(x, y, tag, 10.3, INK, True)
            for k, (co, u) in enumerate([(TEAL, a), (CUT, b)]):
                yy = y - 12 + 11 * k
                p.rect(min(sc(0), sc(u)), yy - 4, abs(sc(u) - sc(0)), 8, co)
                if sc(u) < sc(0):
                    p.text(sc(0) + 5, yy, sign(u, 3), 9.05, GOLDD, True)
                elif sc(u) > sc(ticks[-1]) - 29:
                    p.right(sc(u) - 5, yy, sign(u, 3), 8.85, WHITE, True)
                else:
                    p.text(sc(u) + 4, yy, sign(u, 3), 9.05, TEAL if not k else GOLDD, True)
            p.mark(sc(fixed), y + 12, 3.45, WHITE, "o", NAVY, 1.33)
            p.mark(sc(t), y + 12, 3.04, INK, "d", WHITE, 0.38)
    p.center(
        252,
        612,
        "Differences in recall and pixel false-positive rate (FPR), in percentage points",
        10.15,
        INK,
    )
    p.center(
        252,
        629,
        "Score and cutoff components sum to the total. The two panels use different scales.",
        9.9,
        MID,
    )


def draw():
    p = Plate(
        7,
        638,
        "Teacher eligibility and score versus cutoff changes on the first CiF photographs",
        photo=True,
    )
    screen(p)
    threshold(p)
    p.finish()


if __name__ == "__main__":
    draw()
