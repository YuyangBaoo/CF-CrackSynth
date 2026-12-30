"""Spatial predictions on the two historical examples, no reproduction of a provider photograph."""

import numpy as np
from common import Plate, INK, MID, MAJOR, WHITE, sign
from fixed_inputs import test_example
from reportlab.lib.colors import HexColor

REFERENCE = "#D3DEE8"
FALSE = "#D97319"
TRUE = "#00463D"
ADDED = "#1A438B"
LOST = "#B3473B"


def cells(p, v, x, y, side, color):
    # One contiguous fill per horizontal run. The binning of reference
    # occupancy does not modify a single prediction or correctness count.
    p.c.saveState()
    p.c.setFillColor(HexColor(color))
    path = p.c.beginPath()
    size = side / len(v)
    for row, line in enumerate(v):
        edges = np.flatnonzero(np.diff(np.r_[False, line, False])).reshape(-1, 2)
        for i, j in edges:
            path.rect(
                x + size * int(i), p.h - y - size * (row + 1), size * int(j - i), size
            )
    p.c.drawPath(path, stroke=0, fill=1)
    p.c.restoreState()


def change(p, x, y, w, ins, pa):
    # Leaders are centered on native pixels. Only the symbols are enlarged.
    for v, c, m in [(pa & ~ins, ADDED, "d"), (ins & ~pa, LOST, "x")]:
        a, b = np.where(v)
        for r, s in zip(a, b):
            px = x + (s + 0.5) * w / 256
            py = y + (r + 0.5) * w / 256
            p.mark(
                px,
                py,
                1.84 if m == "d" else 1.57,
                c,
                m,
                WHITE if m == "d" else None,
                0.79 if m == "x" else 0.27,
            )
        assert len(a) == int(v.sum())


def draw():
    p = Plate(
        5,
        471,
        "Two original test examples under a 1% target-wide pixel false-positive budget",
    )
    p.swatch(6, 10, REFERENCE, "Labeled cell", 10.8, MAJOR)
    p.key(100, 10, "o", TRUE, "Hit (TP)", 10.8)
    p.swatch(177, 10, FALSE, "False positive (FP)", 10.8)
    p.key(311, 10, "d", ADDED, "Added", 10.8)
    p.mark(407, 10, 3.1, LOST, "x", lw=1.26)
    p.text(416, 10, "Removed", 10.8, INK)
    p.line(1, 25, 503, 25, MID, 0.67)
    step = 173
    for i, (target, src, tar, n) in enumerate(
        [
            ("crack500", "CrackTree260", "CRACK500", "800"),
            ("cracktree260", "S2DS", "CrackTree260", "21"),
        ]
    ):
        y = 74 + i * 223
        row = {m: test_example(target, m, 1) for m in ["Hard", "Insert", "Paired"]}
        gt = row["Paired"][0]
        occupancy = gt.reshape(64, 4, 64, 4).any((1, 3))
        p.center(252, y - 34, src + "   →   " + tar + "     " + n, 12.15, INK, True)
        if i:
            p.line(1, y - 50, 503, y - 50, MAJOR, 0.68, [3.5, 3.5])
        for j, desc in enumerate(["Insert", "Paired", "Paired − Insert"]):
            x = 4 + step * j
            w = 150
            p.text(x, y - 13, "(" + ("abcdef"[3 * i + j]) + ")", 11.75, INK, True)
            p.center(x + 75, y - 13, desc, 11.65, INK, True)
            p.rect(x, y, w, w, "#FBFCFD")
            cells(p, occupancy, x, y, w, REFERENCE)
            if j < 2:
                _, pred, z = row[desc]
                cells(p, pred & ~gt, x, y, w, FALSE)
                hits = pred & gt
                for r, s in zip(*np.nonzero(hits)):
                    p.circle(
                        x + (s + 0.5) * w / 256, y + (r + 0.5) * w / 256, 0.76, TRUE
                    )
                a, b = f"{int(z['tp']):,}", f"{int(z['fp']):,}"
            else:
                pa, ins = row["Paired"][1], row["Insert"][1]
                add, drop = pa & ~ins, ins & ~pa
                flips = tuple(
                    int((mask & label).sum())
                    for label in (gt, ~gt)
                    for mask in (add, drop)
                )
                assert flips == [(1, 0, 52, 51), (3, 4, 6, 16)][i]
                assert add.sum() + drop.sum() == [104, 29][i]
                change(p, x, y, w, ins, pa)
                a, b = [
                    sign(int(row["Paired"][2][q]) - int(row["Insert"][2][q]), 0)
                    for q in ["tp", "fp"]
                ]
            p.rect(x, y, w, w, None, MAJOR, 0.6)
            p.center(x + 39, y + 162, "TP  " + a, 10.8, TRUE, True)
            p.center(x + 111, y + 162, "FP  " + b, 10.8, "#924304", True)
    p.line(1, 469, 503, 469, MID, 0.67)
    p.finish()
