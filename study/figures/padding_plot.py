"""A padding failure, its frequency and sensitivity to removing padded loss sites."""

import hashlib

import numpy as np
from common import (
    CROP,
    DRAWDIR,
    GOLD,
    HOT,
    INK,
    MID,
    NAVY,
    RULE,
    TEAL,
    WHITE,
    B,
    D,
    F,
    Plate,
    axis,
    choose,
    read,
    rows,
    shade,
    sign,
    tnames,
    training_display,
)
from PIL import Image


def tick(p, x, y, L, z, total, vert=False):
    a = x + z / total * L if not vert else x
    b = y + z / total * L if vert else y
    if vert:
        p.line(a - 3, b, a, b, INK)
        p.right(a - 5, b, f"{z:,}", 9.2, MID)
    else:
        p.line(a, b, a, b + 3, INK)
        p.center(a, b + 10.3, f"{z:,}", 9.2, MID)


def scene(p):
    row, valid, b, summary = training_display(15)
    ori = np.load(B / "cases/15/original.npy", allow_pickle=False)
    h, w = ori.shape[:2]
    assert (w, h) == (653, 490) and row["background_id"] == "cif/5986"
    assert hashlib.sha256(str((w, h)).encode() + ori.tobytes()).hexdigest() == row["pixel_sha256"]
    full = np.pad(ori, ((0, 1024 - h), (0, 1024 - w), (0, 0)), mode="edge")
    assert np.array_equal(
        np.asarray(Image.fromarray(full).resize((256, 256), Image.Resampling.BILINEAR)), b
    )
    summary2 = read(DRAWDIR / "readouts.json")["corner"]
    ct = np.asarray(summary2["bins"])
    assert int(valid.sum()) == summary["totals"]["eligible"]
    assert ct.sum() == summary["outside_core"] == summary["totals"]["core"] == 292
    assert summary["outside_support"] == summary["totals"]["support"] == 1420
    assert np.array_equal(summary2["original_corner"], ori[-1, -1])
    u, v = summary2["min_xy"]
    assert (u * 4 + 2) > w and (v * 4 + 2) > h
    assert summary2["before"] == ori[-1, -1].mean()
    p.panel(9, "a", "Edge replication before insertion", 2, 243)
    p.panel(9, "b", "Inserted core on the training grid", 259, 243)
    L = 201
    y = 35
    x = 30
    l = 282
    ph, pw = h * L / 1024, w * L / 1024
    p.center(x + L / 2, 24, "CiF 5986     /     1,024 × 1,024 pixels", 9.6, MID)
    p.center(l + L / 2, 24, "CrackTree260     /     pair 15 of 64", 9.6, MID)
    p.img(full, x, y, L, frame=MID)
    # The border marks the photograph. No donor shape is approximated by a rectangle.
    p.high(x, y, pw, ph)
    p.line(x + pw, y + ph, x + L, y + ph, INK, 0.81, [3, 2])
    p.line(x + pw, y + ph, x + pw, y + L, INK, 0.81, [3, 2])
    for ax, ay, wd, s in [
        (x + pw + (L - pw) / 2, y + ph / 2, 61, "Last column"),
        (x + pw / 2, y + ph + (L - ph) / 2, 49, "Last row"),
    ]:
        p.rect(ax - wd / 2, ay - 7, wd, 14, WHITE, MID, 0.49)
        p.center(ax, ay, s, 9.2, INK, True)
    p.circle(x + pw, y + ph, 2.4, CROP, INK, 0.64)
    p.arrow(x + pw + 24, y + ph + 31, x + pw + 2, y + ph + 2, INK, 0.83, 4)
    p.center(x + (L + pw) / 2, y + ph + 43, "One corner", 10, INK, True)
    p.center(x + (L + pw) / 2, y + ph + 56, "pixel copied", 10, INK, True)
    p.rect(l, y, L, L, "#F5F7F6")
    p.rect(l, y, pw, ph, "#DDEEEE")
    for i in range(9):
        p.line(l + L * i / 8, y, l + L * i / 8, y + L, RULE, 0.52)
        p.line(l, y + L * i / 8, l + L, y + L * i / 8, RULE, 0.52)
    p.rect(l, y, L, L, None, MID, 0.72)
    p.rect(l, y, pw, ph, None, TEAL, 1.5)
    p.center(l + pw / 2, y + ph / 2 - 9, "Original photograph", 10.4, TEAL, True)
    p.center(l + pw / 2, y + ph / 2 + 6, "653 × 490 pixels", 10.1, INK)
    p.center(l + pw / 2, y + ph / 2 + 22, "0 core pixels", 10.2, TEAL, True)
    for i, j in zip(*np.nonzero(ct)):
        z = int(ct[i, j])
        a, r = l + L * j / 8, y + L * i / 8
        d = L / 8.0
        # Numeric cells count selected centers. Slice cells at the source limits.
        p.rect(a + 0.45, r + 0.45, d - 0.9, d - 0.9, shade("#9C3829", 0.10 + 0.90 * z / ct.max()))
        p.center(a + d / 2, r + d / 2, str(z), 10.9, WHITE if z >= 59 else INK, True)
    for z in [0, w, 1024]:
        tick(p, x, y + L, L, z, 1024)
    for z in [0, h, 1024]:
        tick(p, x, y, L, z, 1024, True)
    for z in [0, 64, 128, 192, 256]:
        tick(p, l, y + L, L, z, 256)
        tick(p, l, y, L, z, 256, True)
    p.center(x + L / 2, 263, "Gold outline = original photograph", 10, MID)
    p.center(x + L / 2, 277, "Corner pixel RGB = (227, 253, 218)", 9.7, MID)
    p.center(l + L / 2, 263, "Counts per 32 × 32 block, all 292 in padding", 10, INK)
    p.center(
        l + L / 2,
        277,
        f"Mean core intensity   {summary2['before']:.1f} to {summary2['after']:.1f}",
        9.7,
        MID,
    )


def exposure(p):
    tab = rows(F / "padded_sources.csv")
    p.panel(297, "c", "Training pairs with some or all of the core in padding")
    p.key(132, 319, "s", GOLD, "Part of core")
    p.key(237, 319, "s", HOT, "Entire core")
    p.right(500, 319, "64 pairs per source", 9.45, MID)
    a = 103
    z = 410
    f = axis(p, a, z, 330, 434, [0, 3, 6, 9, 12, 15], digits=0)
    p.line(a, 434, z, 434, MID, 0.7)
    for i, src in enumerate(D):
        r = choose(tab, source=src)
        n = int(r["affected"])
        allin = int(r["all_outside"])
        part = n - allin
        y = 340 + i * 21
        assert 0 <= part and int(r["pairs"]) == 64
        p.right(a - 10, y, tnames[src], 10.4, INK)
        for flag, left, num0, color in [(0, 0, part, GOLD), (1, part, allin, HOT)]:
            if num0:
                p.rect(f(left), y - 6.35, f(num0) - f(0), 12.7, color)
                p.center(
                    f(left + num0 / 2), y, str(num0), 9.45, INK if color == GOLD else WHITE, True
                )
        p.text(f(n) + 6, y, str(n), 9.7, INK, True)
    assert (
        sum(int(r["affected"]) for r in tab) == 36
        and sum(int(r["all_outside"]) for r in tab) == 21
    )
    p.center(257, 458, "Number of affected training pairs", 10.25, INK)


def effects(p):
    fit = rows(F / "masked_by_source.csv")
    omit = rows(F / "masked_omissions.csv")
    p.panel(484, "d", "Paired − Hard", 2, 245)
    p.panel(484, "e", "Paired − Insert", 258, 244)
    for j, key, marks in [
        (0, "H", [-0.30, -0.20, -0.10, 0, 0.10, 0.20]),
        (1, "v6_unlinked", [-0.012, -0.008, -0.004, 0, 0.004, 0.008]),
    ]:
        m = choose(fit, source="all", first="v6", second=key)
        r = choose(omit, omitted="cracktree260", first="v6", second=key)
        x = 1 + j * 253
        sc = axis(p, x + 70, x + 228, 501, 587, marks, digits=2 if not j else 3)
        for i, (data, tag, name, colr, shape) in enumerate(
            [
                (m, "original", "Original", NAVY, "o"),
                (m, "masked", "Mask", TEAL, "s"),
                (r, "masked", "Mask¹", HOT, "d"),
            ]
        ):
            y = 514 + i * 29
            v, lo, hi = [float(data[tag + end]) * 100 for end in ["", "_lo95", "_hi95"]]
            assert marks[0] <= lo <= v <= hi <= marks[-1]
            p.right(x + 54, y - 5.2, name, 9.8, INK, True)
            p.right(x + 54, y + 6.7, sign(v, 4 if j else 3), 9.9, colr)
            p.line(sc(lo), y, sc(hi), y, colr, 1.25)
            for k in (lo, hi):
                p.line(sc(k), y - 3.0, sc(k), y + 3.0, colr, 1)
            p.mark(sc(v), y, 3.4, colr, shape, WHITE, 0.4)
        p.line(sc(marks[0]), 587, sc(marks[-1]), 587, MID, 0.7)
    p.center(
        252,
        616,
        "Recall difference at 1% false-positive rate (percentage points, 95% intervals)",
        10.1,
        INK,
    )
    p.center(
        252,
        632,
        "Mask omits the loss on padded pixels.     ¹ The three CrackTree260 runs are also excluded.",
        9.8,
        MID,
    )


def draw():
    p = Plate(
        5,
        640,
        "Where edge replication affects training and how masking changes recall",
        photo=True,
    )
    scene(p)
    exposure(p)
    effects(p)
    p.finish()
