"""Reference overlays from the four frozen examples. No smoothing of any binary prediction."""

import numpy as np
from common import DARK, GOLDD, INK, MID, NAVY, RULE, TEAL, B, Plate, R, pixels, read
from reportlab.lib.colors import HexColor

ADDED = "#7AFFDD"
REMOVED = "#FF6936"
COMMON = "#465D6B"
HIT = "#008B68"
MISS = "#001C51"
EXCESS = "#FFB01C"


def change_window(u, v, n=64):
    """All origins, first row-major maximum. The labels never enter this selection."""
    assert u.shape == v.shape == (608, 608) and u.dtype == v.dtype == np.dtype("bool")
    change = u != v
    t = np.pad(change.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    cnt = t[n:, n:] - t[:-n, n:] - t[n:, :-n] + t[:-n, :-n]
    y, x = map(int, np.unravel_index(cnt.argmax(), cnt.shape))
    sl = np.s_[y : y + n, x : x + n]
    code = u[sl].astype(np.uint8) + 2 * v[sl].astype(np.uint8)
    added, removed = [int(np.count_nonzero(code == k)) for k in (2, 1)]
    assert added + removed == cnt.max()
    return x, y, code, added, removed


def draw_change(p, x, y, side, code):
    """Integer cell boundaries in PDF vector coordinates, with no smoothing or dilation."""
    assert code.shape == (64, 64)
    p.rect(x, y, side, side, DARK)
    k = side / len(code)
    for col, idx in ((COMMON, 3), (ADDED, 2), (REMOVED, 1)):
        path = p.c.beginPath()
        active = False
        for y0, line in enumerate(code == idx):
            for i, j in np.flatnonzero(np.diff(np.r_[False, line, False])).reshape(
                -1, 2
            ):
                path.rect(x + k * int(i), p.h - y - k * (y0 + 1), k * int(j - i), k)
                active = True
        if active:
            p.c.saveState()
            p.c.setFillColor(HexColor(col))
            p.c.drawPath(path, fill=1, stroke=0)
            p.c.restoreState()


def point_label(p, i, x, y, side, truth, prediction):
    """Mark one measured pixel with a leader, leaving the mask values untouched."""
    # Local coordinates within each frozen 608-pixel detail. Text is placed over
    # background. The pointer stops just short of the selected reference pixel.
    tag, col, row, lx, ly = [
        ("TP", 518, 106, 93, 38),
        ("FP", 92, 45, 36, 31),
        ("FN", 167, 150, 17, 58),
        ("FP", 219, 168, 86, 28),
    ][i]
    classes = {"TP": (True, True), "FN": (True, False), "FP": (False, True)}
    assert (truth[row, col], prediction[row, col]) == classes[tag]
    x1, y1 = (col + 0.5) * side / 608, (row + 0.5) * side / 608
    occupancy = np.pad(
        (truth | prediction).astype(int).cumsum(0).cumsum(1), [(1, 0)] * 2
    )

    def acceptable(u, v):
        a, b = int((u - 11) * 608 / side), int((u + 11) * 608 / side) + 1
        c, d = int((v - 7) * 608 / side), int((v + 7) * 608 / side) + 1
        if (u - x1) ** 2 + (v - y1) ** 2 < 18**2 or (u - x1) ** 2 + (
            v - y1
        ) ** 2 > 54**2:
            return False
        return (
            occupancy[d, b] - occupancy[c, b] - occupancy[d, a] + occupancy[c, a] == 0
        )

    _, a, b = min(
        ((u - lx) ** 2 + (v - ly) ** 2, u, v)
        for u in range(13, 129)
        for v in range(9, 133)
        if acceptable(u, v)
    )
    length = float(np.hypot(x1 - a, y1 - b))
    tx, ty = x + x1 + 1.75 * (a - x1) / length, y + y1 + 1.75 * (b - y1) / length
    p.arrow(x + a, y + b, tx, ty, "#FFFFFF", 2.5, 5.7)
    p.arrow(x + a, y + b, tx, ty, INK, 1.03, 4.2)
    p.rect(x + a - 9.8, y + b - 6.1, 19.6, 12.2, "#FFFFFF", INK, 0.55)
    p.center(x + a, y + b, tag, 9.2, INK, True)


def picture(p, i, r, reg, diff, x, y):
    assert r["uid"] == reg["uid"] == diff["uid"]
    with np.load(B / "cases/checked" / f"{r['zero_index']:03d}.npz") as f:
        rgb, ref, masks = f["rgb"], f["ref"], f["p"]
    z = reg["window"]
    y0, x0 = z["y"], z["x"]
    assert z["width"] == z["height"] == 608
    s = np.s_[y0 : y0 + 608, x0 : x0 + 608]
    assert not (ref[s] >= 8).any()
    t = (ref[s] & 7) > 0
    pred = masks[2][s]
    data = rgb[s].copy()
    # Only the three named categories replace the photograph at registered pixels.
    for m, c in [(t & pred, HIT), (~t & pred, EXCESS), (t & ~pred, MISS)]:
        data[m] = pixels(c)
    assert np.array_equal(data[~(t | pred)], rgb[s][~(t | pred)])
    name = r["uid"].split("/")[-1]
    L = 144
    p.panel(y, "abef"[i], "CiF " + name, x, L, 11.9)
    p.img(data, x, y + 14, L, frame=RULE, sample="overlay")
    point_label(p, i, x, y + 14, L, t, pred)
    xx = x + 154
    p.center(xx + 41, y, "Photo Dice" if i != 3 else "Photo FP", 11.5, INK, True)
    for j, (tag, c) in enumerate([("Hard", NAVY), ("Insert", GOLDD), ("Paired", TEAL)]):
        val = f"{r['dice'][j]:.4f}" if i != 3 else f"{r['fp'][j]:,}"
        p.text(xx, y + 26 + 19 * j, tag, 10.5, c, True)
        p.right(xx + 82, y + 26 + 19 * j, val, 10.7, INK)
    p.line(xx, y + 83, xx + 82, y + 83, RULE, 0.72)
    a = r["tp"][2] - r["tp"][1]
    b = r["fp"][2] - r["fp"][1]
    assert a + b == diff["after_pairing_added"] - diff["after_pairing_removed"]
    for j, (lab, v) in enumerate([("TP", a), ("FP", b)]):
        loc = y + 108 + 27 * j
        p.text(xx, loc, "Δ" + lab, 10.5, MID)
        p.right(xx + 82, loc, f"{v:+,}" if v else "0", 10.65, INK, True)
    if i < 2:
        qx, qy, code, added, removed = change_window(masks[1][s], masks[2][s])
        print(
            "CiF", name, "64 px inset x,y", x0 + qx, y0 + qy, "+", added, "-", removed
        )
        p.high(x + qx * L / 608, y + 14 + qy * L / 608, 64 * L / 608, 64 * L / 608)
        return code, added, removed, name


def enlargement(p, j, x, y, res):
    code, a, b, name = res
    p.panel(y, "cd"[j], "CiF " + name + "     detail", x, 144, 11.65)
    draw_change(p, x + 8, y + 14, 128, code)
    xx = x + 154
    p.center(xx + 41, y, "Pixels", 11.25, INK, True)
    for k, (text, value, c) in enumerate(
        [
            ("Added", a, ADDED),
            ("Removed", b, REMOVED),
            ("Shared", int((code == 3).sum()), COMMON),
        ]
    ):
        loc = y + 42 + 36 * k
        p.rect(xx, loc - 6, 12, 12, DARK)
        p.rect(xx + 2, loc - 4, 8, 8, c)
        p.text(xx + 16, loc, text, 10.1, INK)
        p.right(xx + 82, loc, f"{value:,}", 10.4, MID, True)


def draw():
    data = list(
        zip(
            read(R / "cases.json"),
            read(R / "regions.json"),
            read(R / "case_check.json"),
            strict=True,
        )
    )
    assert len(data) == 4
    p = Plate(
        7,
        564,
        "Paired prediction errors and local changes relative to Insert on four CiF photographs",
        photo=True,
    )
    p.swatch(6, 9, HIT, "Hit (TP)", 10.5)
    p.swatch(88, 9, MISS, "Miss (FN)", 10.5)
    p.swatch(175, 9, EXCESS, "False positive (FP)", 10.5)
    p.high(291, 5, 12, 9)
    p.text(311, 9, "64 × 64 detail", 10.5)
    p.right(499, 9, "Δ = Paired − Insert", 10.5, INK, True)
    p.line(2, 23, 502, 23, MID, 0.62)
    for j, x in enumerate([4, 264]):
        res = picture(p, j, *data[j], x, 41)
        enlargement(p, j, x, 222, res)
        picture(p, j + 2, *data[j + 2], x, 397)
    p.line(2, 380, 502, 380, RULE, 0.75, [3, 3])
    p.finish()


if __name__ == "__main__":
    draw()
