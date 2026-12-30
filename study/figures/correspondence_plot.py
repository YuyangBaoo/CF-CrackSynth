"""A two-pixel calculation and the same loss question over all the recorded models."""

import numpy as np
from common import (
    DRAWDIR,
    GOLD,
    GOLDD,
    INK,
    MAJOR,
    MID,
    TEAL,
    WHITE,
    F,
    Plate,
    axis,
    choose,
    num,
    read,
    rows,
)


def links(p, ix, x, y, ex):
    p.panel(y, "ab"[ix], ["Same locations", "Exchanged locations"][ix], x, 239)
    y += 14
    p.border(x + 0.5, y, 238, 123, MAJOR, 4.5, 0.78, [4, 3])
    xl = x + 64
    xr = x + 175
    for t, xx in [("Native score", x + 42), ("Edited score", x + 197)]:
        p.center(xx, y + 14, t, 10.45, INK, True)
    s = [y + 42, y + 79]
    for j, yy in enumerate(s):
        c = (TEAL, GOLDD)[j]
        code = "AB"[j]
        for a, pix, off in [(xl, ex["q"][j], -1), (xr, ex["p"][j], 1)]:
            label = num(pix, 5) if pix >= 0.00001 else "<0.00001"
            if off < 0:
                p.right(a - 12, yy, label, 9.7, INK)
            else:
                p.text(a + 12, yy, label, 9.7, INK)
            p.circle(a, yy, 7.55, c)
            p.center(a, yy, code, 9.45, WHITE, True)
    for j, yy in enumerate(s):
        t = s[1 - j if ix else j]
        if ix and j:
            p.line(xl + 9, yy - 3, xr - 10, t + 3, WHITE, 4)
        p.arrow(
            xl + 9,
            yy + (2.9 * (-1) ** j if ix else 0),
            xr - 10,
            t - (3.1 * (-1) ** j if ix else 0),
            [TEAL, GOLDD][j],
            1.35,
            5,
        )
    v = ex[("aligned", "crossed")[ix]]
    p.center(x + 119, y + 107, f"Mean absolute difference = {v:.5f}", 10.9, INK, True)


def costs(p, rec):
    allrows = rows(F / "bounds.csv")
    p.center(252, 246, "Share of the possible cost reduction at fixed scores (%)", 12.1, INK, True)
    p.center(
        252,
        264,
        "0% = mean over all permutations                 100% = minimum over all permutations",
        10.3,
        MID,
    )
    p.swatch(178, 286, GOLD, "Insert", 10.2)
    p.swatch(259, 286, TEAL, "Paired", 10.2)
    for j, s in enumerate(["Real-only", "Archived", "CiF", "DeepCrack"]):
        p.right(69, 338 + j * 35, s, 10.5, INK)
    for i, (domain, txt) in enumerate(
        [("outside", "Exterior consistency"), ("lift", "Core margin")]
    ):
        x = 77 + 216 * i
        p.panel(306, chr(i + 99), txt, x - 1, 203, 11.4)
        sc = axis(p, x, x + 160, 321, 461, [0, 25, 50, 75, 100], digits=0)
        p.line(x, 461, x + 160, 461, MID, 0.72)
        for j, series in enumerate("ABCD"):
            for h, (arm, c) in enumerate([("v6_unlinked", GOLD), ("v6", TEAL)]):
                row = choose(allrows, series=series, arm=arm, term=domain)
                m, b, t = [float(row[k]) for k in ["average", "low", "observed"]]
                k = 100 * (m - t) / (m - b)
                assert abs(k - 100 * float(row["fraction"])) < 1e-8
                yy = 332.2 + 35 * j + h * 11.9
                p.rect(x, yy - 4.65, sc(k) - x, 9.3, c)
                p.text(sc(k) + 4, yy, num(k, 2), 9.5, INK, False)
    p.center(
        251,
        491,
        "Costs use identical fitted scores for each comparison of assignments.",
        10.15,
        MID,
    )


def draw():
    ex = read(DRAWDIR / "readouts.json")["extrema"]
    assert ex["n"] == 59720 and ex["xy"] == [[231, 173], [22, 182]]
    u, v = np.array(ex["q"]), np.array(ex["p"])
    assert np.isclose(ex["aligned"], np.mean(abs(u - v)))
    assert np.isclose(ex["crossed"], np.mean(abs(u - v[::-1])))
    assert np.isclose(ex["mean"], np.mean(abs(u[:, None] - v[None, :])))
    assert abs(2 * ex["integral"] - (ex["expected"] - ex["observed"])) < 1e-11
    p = Plate(2, 502, "An exact permutation control for spatial correspondence")
    p.center(252, 9, "Two exterior pixels from the Insert model on CiF 2928", 12.3, INK, True)
    p.center(
        252,
        26,
        "A and B have the lowest and highest native scores among 59,720 eligible exterior pixels.",
        10.4,
        MID,
    )
    links(p, 0, 2, 51, ex)
    links(p, 1, 263, 51, ex)
    p.center(
        252,
        205,
        f"Two pixels     /     Mean over both assignments = ({ex['aligned']:.5f} + {ex['crossed']:.5f}) / 2 = {ex['mean']:.5f}",
        10.65,
        INK,
        True,
    )
    p.center(
        252,
        221,
        f"All 59,720 pixels     /     Observed = {ex['observed']:.6f}       Mean over all assignments = {ex['expected']:.6f}",
        10.45,
        INK,
    )
    costs(p, ex)
    p.finish()
