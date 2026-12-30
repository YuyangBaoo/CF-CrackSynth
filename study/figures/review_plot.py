"""Native cell geometry, two transitions on the first sample, and batch intervals on the later sample."""

import sys

import numpy as np
from common import (
    CROP,
    DARK,
    INK,
    MAJOR,
    MID,
    NAVY,
    PLUM,
    RULE,
    SOFT,
    TEAL,
    B,
    Plate,
    R,
    ci,
    find,
    linear,
    num,
    pixels,
    read,
)

sys.path.insert(0, str(B / "rep"))
from workload_cases import select

REF = "#053D70"
NOHIT = "#F5F5FF"


def photo(p, r, j):
    idx = r["index"]
    name = "CiF " + r["uid"].split("/")[-1]
    with np.load(B / "cases/workload" / f"{idx}.npz") as v:
        orig = v["rgb"]
        ref = v["ref"]
    with np.load(B / "rep/stream/cracktree260_0_H.npz") as v:
        hist = v["truth"][idx].ravel()
    h, w = ref.shape
    xs = np.arange(17) * w // 16
    ys = np.arange(17) * h // 16
    check = np.add.reduceat(
        np.add.reduceat(ref, ys[:-1], axis=0, dtype=np.int64),
        xs[:-1],
        axis=1,
        dtype=np.int64,
    )
    assert np.array_equal(check.ravel(), hist)
    assert int(hist.sum()) == r["positive_pixels"]
    # Precompose the reference on the native grid before display downsampling.
    orig[ref] = pixels(REF)
    x0 = [2, 278][j]
    ww = [258, 222][j]
    cx = x0 + 0.5 * ww
    group = ["gained", "lost"][j]
    assert r["group"] == group
    p.center(
        cx,
        8,
        name + "     /     " + ("Hit gained" if not j else "Hit lost"),
        11.5,
        INK,
        True,
        ww,
    )
    for i, m in enumerate(["pool", "quota"]):
        n = len(r[m])
        hit = sum(hist[k] > 0 for k in r[m])
        assert r[m + "_pixels"] == sum(int(hist[k]) for k in r[m])
        tag = "Pooled" if i == 0 else "Five per photo"
        y = 29 + 210 * i
        p.panel(y, "abcd"[2 * i + j], tag, x0 + 9, ww - 18, 11.0)
        x0a, y0a, wa, ha = p.img(orig, x0, y + 11, ww, 166, frame=RULE, dpi_limit=580)
        for code in r[m]:
            a, b = divmod(code, 16)
            x = x0a + wa * xs[b] / w
            yy = y0a + ha * ys[a] / h
            dx = wa * (xs[b + 1] - xs[b]) / w
            dy = ha * (ys[a + 1] - ys[a]) / h
            good = hist[code] > 0
            colr = CROP if good else NOHIT
            p.rect(x + 0.36, yy + 0.36, dx - 0.72, dy - 0.72, None, DARK, 2.05)
            p.rect(x + 0.36, yy + 0.36, dx - 0.72, dy - 0.72, None, colr, 1.1)
            if good:
                p.circle(x + dx / 2, yy + dy / 2, 1.9, CROP, DARK, 0.48)
        p.center(
            cx,
            y + 188,
            (f"{hit}/{n} cells hit" if n else "No checks")
            + f"      {r[m + '_pixels']:,} pixels",
            10.15,
            TEAL if hit else INK,
            True,
        )


def keybox(p):
    for x, c, name in [
        (29, REF, "Crack label"),
        (178, NOHIT, "Checked, no label"),
        (364, CROP, "Checked, label hit"),
    ]:
        y = 449
        p.rect(x, y - 6, 16, 12, "#DFE9EB" if c == REF else MID)
        if c == REF:
            p.line(x + 2, y + 3, x + 14, y - 3, c, 1.75)
        else:
            p.rect(x + 2, y - 4, 12, 8, None, c, 1.05)
        if c == CROP:
            p.circle(x + 8, y, 1.6, c)
        p.text(x + 21, y, name, 9.85, INK)


def analysis(p):
    p.center(252, 474, "1,324 additional photographs   /   55 batches", 12.1, INK, True)
    p.key(62, 494, "o", NAVY, "Pooled", 10.15)
    p.key(198, 494, "s", TEAL, "Five per photo", 10.15)
    p.line(347, 494, 366, 494, PLUM, 1.04, [3, 2])
    p.text(373, 494, "Uniform selection", 10.1)
    for x, hi, lo, metric, ticks, label, letter, x0, wide in [
        (
            54,
            60,
            20,
            "reach",
            [20, 30, 40, 50, 60],
            "Positive photos reached (%)",
            "e",
            2,
            245,
        ),
        (
            297,
            2.4,
            0.6,
            "capture",
            [0.6, 1.2, 1.8, 2.4],
            "Labeled pixels captured (%)",
            "f",
            265,
            235,
        ),
    ]:
        length = 158
        sc = linear(x, x + length, lo, hi)
        chance = (
            100 * float(find("E", q="5", method="per_H")["random_reach"])
            if metric == "reach"
            else 100 * 5 / 256
        )
        p.panel(516, letter, label, x0, wide, 11.25)
        for u in ticks:
            t = sc(u)
            p.line(t, 543, t, 627, SOFT, 0.55)
            p.center(t, 636, f"{u:g}", 9.3, MID)
        p.line(x, 627, x + length, 627, MAJOR, 0.77)
        t = sc(chance)
        p.line(t, 543, t, 627, PLUM, 1.0, [2.6, 2.6])
        p.center(t, 533, num(chance, 2), 9.5, PLUM, True)
        for j, (code, title) in enumerate(
            [("H", "Hard"), ("v6_unlinked", "Insert"), ("v6", "Paired")]
        ):
            y = 557 + j * 28
            if metric == "reach":
                p.text(3, y, title, 10.3, INK, True)
            if j:
                p.line(x - 1, y - 14, x + 199, y - 14, SOFT, 0.5)
            for m, yy, c, kind in [
                (code, y - 6.3, NAVY, "o"),
                ("per_" + code, y + 6.3, TEAL, "s"),
            ]:
                row = find("E", "intervals", q="5", method=m, metric=metric)
                val, l, h = [100 * float(row[k]) for k in ["estimate", "lo95", "hi95"]]
                assert lo < l < val < h < hi
                ci(p, sc, yy, row, c, kind, 3.1, 1.34, 2.85)
                p.right(x + 199, yy, num(val), 9.6, c, True)


def draw():
    rec = select()
    assert rec == read(R / "workload_cases.json")
    p = Plate(
        9, 644, "Where a fixed number of checks goes in a crack survey", photo=True
    )
    for j, r in enumerate(rec):
        photo(p, r, j)
    keybox(p)
    analysis(p)
    p.finish()


if __name__ == "__main__":
    draw()
