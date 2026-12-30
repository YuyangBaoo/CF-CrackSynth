"""A fixed labeled audit window and negative-set errors of the frozen source teachers."""

import numpy as np
from common import (
    DARK,
    GOLD,
    HOT,
    INK,
    MAJOR,
    MID,
    RULE,
    TEAL,
    ORIG,
    tnames,
    linear,
    WHITE,
    B,
    D,
    Plate,
    S,
    choose,
    gridcolor,
    num,
    pixels,
    read,
    rows,
)

VBG = "#A4D6D8"
ERR = "#CC500E"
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
    p.center(252, 9, "CiF 330     /     CrackTree260 teacher", 12.35, INK, True)
    for i, (label, ar) in enumerate(
        [
            ("Photograph", raw),
            ("Crack label", gridcolor(g, WHITE, DARK)),
            ("Eligibility", a),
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
        (21, DARK, "Excluded"),
        (134, VBG, "Eligible"),
        (244, WHITE, "Label, excluded"),
        (378, ERR, "Label, eligible"),
    ]:
        p.swatch(x, 213, c, lab, 10.2, MAJOR if c == WHITE else None)
    z = int(z)
    p.line(2, 232, 502, 232, MAJOR, 0.72)
    p.panel(251, "d", "Overlap in CiF 330")
    for j, (name, total, c) in enumerate(
        [
            ("Labeled pixels", int(g.sum()), HOT),
            ("Eligible pixels", int(eligible.sum()), TEAL),
        ]
    ):
        y = 284 + 34 * j
        p.text(7, y, name, 11.2, INK, True)
        p.right(175, y, f"{z:,} / {total:,}", 11.25, INK)
        p.rect(191, y - 6.6, 245, 13.2, "#E7EEEF")
        r = z / total
        p.rect(191, y - 6.6, 245 * r, 13.2, c)
        p.right(493, y, num(100 * r) + "%", 11.4, c, True)
    p.line(2, 345, 502, 345, MAJOR, 0.72, [3.4, 3])
    p.center(252, 368, "480 windows", 12.2, INK, True)
    p.text(5, 397, "Teacher", 11.05, INK, True)
    tab = rows(ORIG / "teacher_union.csv")
    for j, (metric, x0, letter, label, ticks, co, mark) in enumerate(
        [
            (
                "missed",
                105,
                "e",
                "Labels admitted (%)",
                [60, 70, 80, 90, 100],
                HOT,
                "o",
            ),
            (
                "contamination",
                316,
                "f",
                "Eligible pixels labeled (%)",
                [0, 1, 2, 3, 4, 5],
                TEAL,
                "s",
            ),
        ]
    ):
        p.panel(397, letter, label, x0 - 9, 184, 11.25)
        sc = linear(x0, x0 + 140, ticks[0], ticks[-1])
        for t in ticks:
            p.line(sc(t), 414, sc(t), 584, RULE, 0.55)
            p.center(sc(t), 596, t, 9.85, MID)
        p.line(x0, 584, x0 + 140, 584, MID, 0.75)
        for i, t in enumerate(D + ["pooled"]):
            y = 426 + 27 * i + (8 if i == 5 else 0)
            row = choose(tab, rule=t)
            if not j:
                p.text(5, y, tnames[t] if i != 5 else "Pooled", 10.75, INK, i == 5)
            selected = [r for r in group if t == "pooled" or r["source"] == t]
            sums = tuple(sum(k[g] for k in selected) for g in ("YV", "Y", "V"))
            assert [int(row[f]) for f in ("YV", "Y", "V")] == list(sums)
            assert len(selected) == (2400 if i == 5 else 480)
            a, b, d = [100 * float(row[metric + k]) for k in ("", "_lo", "_hi")]
            assert abs(a - 100 * sums[0] / sums[1 + j]) < 1.0e-10
            assert int(row["draws"]) == 2000 and ticks[0] <= b <= a <= d <= ticks[-1]
            p.line(sc(b), y, sc(d), y, co, 1.43)
            for end in (b, d):
                p.line(sc(end), y - 3, sc(end), y + 3, co, 1.0)
            p.mark(sc(a), y, 3.7 if i == 5 else 3.3, co, mark, WHITE, 0.36)
            p.right(x0 + 180, y, num(a, 2), 10.8, co, i == 5)
    p.line(2, 549, 501, 549, MAJOR, 0.67)
    p.line(2, 612, 501, 612, MID, 0.62)


def draw():
    p = Plate(
        8, 614, "Labeled cracks admitted by the negative screen on CiF", photo=True
    )
    screen(p)
    p.finish()


if __name__ == "__main__":
    draw()
