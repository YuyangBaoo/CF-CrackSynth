"""Where the original scene, the synthetic label and the two comparisons enter."""

import numpy as np
from common import (
    CROP,
    DARK,
    GOLDD,
    GREY,
    HOT,
    INK,
    MAJOR,
    MID,
    NAVY,
    SOFT,
    TEAL,
    WHITE,
    Plate,
    R,
    S,
    gridcolor,
    linear,
    read,
    training_display,
)


def panel(p, y, h, l, s):
    p.border(1.4, y, 501.2, h, NAVY, 7, 0.87, [4.2, 3.1])
    p.text(12, y + 15, "(" + l + ")", 12.3, INK, True)
    p.center(252, y + 15, s, 12.55, INK, True)


def box(p, x, y, w, h, a, b=None, color=TEAL, hi=10.05):
    p.border(x, y, w, h, color, 3.2, 0.92, fill=WHITE)
    p.center(x + w / 2, y + h / 2 - (7 if b else 0), a, hi, color, True, w - 5, sans=True)
    if b:
        p.center(x + w / 2, y + h / 2 + 7, b, 9.7, INK, False, w - 5)


def scene(p, b, v):
    panel(p, 1.5, 136, "a", "Select a target scene and screen its pixels")
    p.img(b, 18, 46, 60, frame=MAJOR)
    p.line(
        18 + 164 * 60 / 256,
        46 + 177.5 * 60 / 256,
        18 + 213 * 60 / 256,
        46 + 177.5 * 60 / 256,
        DARK,
        2.4,
    )
    p.line(
        18 + 164 * 60 / 256,
        46 + 177.5 * 60 / 256,
        18 + 213 * 60 / 256,
        46 + 177.5 * 60 / 256,
        CROP,
        1.25,
    )
    p.center(48, 34, "CiF 2928", 10.65, INK, True)
    p.center(48, 118, "Unlabeled", 10, INK)
    p.line(80, 75, 98, 75, MID, 1.03)
    p.circle(98, 75, 1.6, MID)
    for y in [53, 101]:
        p.route([(98, 75), (98, y), (118, y)])
    box(p, 121, 34, 118, 38, "Frozen ranker", "Source seed 1", NAVY)
    box(p, 121, 82, 118, 38, "Frozen teacher", "Source seed 0", NAVY)
    p.arrow(241, 53, 260, 53)
    p.arrow(241, 101, 260, 101)
    p.center(331, 45, "Rank 131 of 380", 10.4, INK, True)
    p.center(331, 60, "95th qualifying window", 9.8, MID)
    p.center(331, 94, "Four aligned views", 10.4, INK, True)
    p.center(331, 108, "Screen out likely cracks", 9.8, MID)
    p.route([(395, 53), (407, 53), (407, 77), (427, 77)])
    p.line(395, 101, 407, 101, MID, 1)
    p.line(407, 101, 407, 77, MID, 1)
    p.circle(407, 77, 1.65, MID)
    p.center(460, 34, "Eligible pixels", 10.65, INK, True)
    p.gridmap(gridcolor(v, "#8DCDD0", DARK), 430, 46, 60, MAJOR)
    p.center(460, 118, "61,068 in teal", 9.9, INK)


def profile(p, b, s):
    panel(p, 154, 219, "b", "Insert a labeled crack in the same scene")
    z = s["profile"]
    xs = np.arange(z["first"], z["last"] + 1) + 1
    r = z["row"] + 1
    target = z["center"] + 1
    y0 = np.array(z["native_sum"]) / 3
    y1 = np.array(z["edited_sum"]) / 3
    regions = np.array(z["region"])
    pos = np.where(xs == target)[0][0]
    assert (r, target, round(y0[pos]), round(y1[pos])) == (178, 189, 179, 65)
    assert np.array_equal(b[r - 1, xs - 1].sum(axis=1), z["native_sum"])
    p.center(78, 190, "Source mask 152", 10.45, INK, True)
    p.center(78, 204, "Rotate, resize and place", 9.75, MID)
    p.arrow(78, 212, 78, 228, TEAL, 1.15)
    p.border(16, 231, 124, 52, TEAL, 3.2, 0.95, fill=WHITE)
    p.center(78, 243, "CiF 2928", 10.2, TEAL, True, sans=True)
    p.center(78, 258, "185 core pixels", 10.15, INK)
    p.center(78, 272, "1,348 in core and halo", 9.85, MID)
    p.arrow(143, 257, 163, 257, TEAL, 1.05)
    p.center(78, 307, "Row 178, column 189", 10.4, INK, True)
    p.center(55, 326, "179", 13.4, NAVY, True)
    p.arrow(71, 326, 86, 326, INK)
    p.center(102, 326, "65", 13.4, HOT, True)
    p.center(78, 345, "Mean RGB intensity", 9.85, INK)
    l = 198
    rt = 478
    top = 213
    bot = 291
    xx = linear(l, rt, xs[0] - 0.5, xs[-1] + 0.5)
    yy = linear(bot, top, 0, 255)
    p.center((l + rt) / 2, 189, "Measured intensity along row 178", 10.7, INK, True)
    for i, c, nm in [(236, NAVY, "Native"), (309, HOT, "Edited")]:
        p.line(i, 202, i + 19, 202, c, 1.3, [3.5, 2] if c == NAVY else None)
        p.text(i + 24, 202, nm, 9.5, INK)
    p.rect(390, 198, 9, 8, "#DFE6E8")
    p.text(403, 202, "Halo", 9.5, INK)
    p.rect(439, 198, 9, 8, "#FCE1B2")
    p.text(452, 202, "Core", 9.5, INK)
    for k, c in [(1, "#E4EBED"), (2, "#FCE1B2")]:
        for i, j in np.flatnonzero(np.diff(np.r_[False, regions == k, False])).reshape(-1, 2):
            p.rect(xx(xs[0] + i - 0.5), top, (j - i) * (rt - l) / 49, bot - top, c)
    for y in [0, 64, 128, 192, 255]:
        p.line(l, yy(y), rt, yy(y), SOFT if y else MID, 0.55)
        p.right(l - 5, yy(y), str(y), 9.15, MID)
    p.line(l, top, l, bot, MID, 0.65)
    for i in [165, 177, 189, 201, 213]:
        p.line(xx(i), bot, xx(i), bot + 3.4, MID, 0.58)
        p.center(xx(i), bot + 11, str(i), 9.4, INK, i == target)
    p.center((l + rt) / 2, 316, "Column on the 256 × 256 grid", 9.7, MID)
    p.poly([(xx(x), yy(y)) for x, y in zip(xs, y1)], None, HOT, 1.52, False)
    for u in range(len(xs) - 1):
        x0 = xx(xs[u])
        x1 = xx(xs[u + 1])
        p.line(
            x0, yy(y0[u]), x0 + (x1 - x0) * 0.69, yy(0.31 * y0[u] + 0.69 * y0[u + 1]), NAVY, 1.18
        )
    for a, c in [(y0, NAVY), (y1, HOT)]:
        p.circle(xx(target), yy(a[pos]), 2.95, c, WHITE, 0.62)
    p.right(l - 6, 335, "Label", 9.9, INK, True)
    p.right(l - 6, 353, "Link", 9.9, INK, True)
    for k in range(3):
        for i, j in np.flatnonzero(np.diff(np.r_[False, regions == k, False])).reshape(-1, 2):
            start = xx(xs[0] + i - 0.5)
            w = (j - i) * (rt - l) / 49
            p.rect(start, 329, w, 12, "#F2B958" if k == 2 else "#DDE7E9")
            p.rect(start, 347, w, 12, [NAVY, GREY, TEAL][k])
    for x in [174, 204]:
        p.center(xx(x), 335, "0", 9.7, INK, True)
        p.center(xx(x), 353, "Consistency", 9.3, WHITE, True)
    p.center(xx(189), 335, "1", 9.8, INK, True)
    p.center(xx(189), 353, "Lift", 9.25, WHITE, True)
    for x in [184.5, 193.5]:
        p.center(xx(x), 353, "–", 10, MID)


def learn(p):
    panel(p, 390, 235, "c", "Train one segmentor on the source and both target views")
    for y, a, b, c in [
        (439, "Labeled source", "Image and mask", NAVY),
        (483, "Native target", "Original scene", TEAL),
        (571, "Edited target", "Same scene with crack", GOLDD),
    ]:
        box(p, 13, y - 17, 126, 34, a, b, c, 9.65)
        p.arrow(141, y, 164, y, MID, 1.05, 4.1)
        p.arrow(273, y, 321, y, c, 1.06, 4.2)
    p.arrow(76, 503, 76, 551, MID, 0.92, 4)
    p.rect(26, 519, 100, 15, WHITE)
    p.center(76, 526, "Insertion in (b)", 10.15, INK)
    p.border(167, 422, 104, 166, TEAL, 5, 1.08, fill="#F0F8F7")
    for k, txt in enumerate(["Trainable", "U-Net"]):
        p.center(219, 464 + 15 * k, txt, 10.9, TEAL, True, sans=True)
    p.center(219, 507, "Shared weights", 10.4, INK)
    p.center(219, 528, "100 updates", 10.2, INK)
    p.center(219, 543, "per run", 10.1, MID)
    for y, slot, c, s, dy in [(483, 521, TEAL, "q", -10), (571, 533, GOLDD, "p", 10)]:
        p.center(296, y + dy, s, 11.65, INK, True, italic=True)
        p.circle(296, y, 2.05, c)
        p.route([(296, y), (296, slot), (321, slot)], c, 1.03, 4.2)
    box(p, 324, 422, 163, 34, "Source loss", "All labeled source pixels", NAVY)
    box(p, 324, 466, 163, 34, "Negative loss × 0.08", "Eligible native pixels", TEAL)
    p.border(324, 509, 163, 36, HOT, 3.2, 1.05, fill="#FCF4EE")
    p.center(405.5, 520, "Pairing loss × 0.03", 10.05, HOT, True, sans=True)
    p.center(405.5, 534, "Exterior consistency and core lift", 9.7, INK)
    box(
        p,
        324,
        554,
        163,
        34,
        "Segmentation loss × 0.20",
        "Eligible pixels after insertion",
        GOLDD,
        9.65,
    )
    p.center(
        252,
        601,
        "Insert uses the three single-view losses. Paired also links the target predictions.",
        10.35,
        INK,
    )
    p.center(252, 615, "At inference the segmentor receives only the original view.", 10.25, MID)


def draw():
    row, v, b, s = training_display(50)
    with np.load(R / "screen_train.npz") as z:
        j = list(z["ids"]).index(row["background_id"])
        assert np.array_equal(v, np.unpackbits(z["eligible"][j], axis=1).astype(bool))
    rank = read(S / "models/A/cracktree260_to_cif/rank.json")
    item = next(r for r in rank["ranks"] if r["uid"] == row["background_id"])
    a = [r for r in rank["draws"] if r["status"] == "accepted"][49]
    assert (
        row["background_id"] == "cif/2928"
        and item["rank"] == 131
        and a["fingerprint"] == s["fingerprint"]
        and a["seed"] == 2123
    )
    assert row["source_id"].endswith("/000152") and int(v.sum()) == 61068
    assert sum(int(bool(z.get("eligible"))) for z in rank["ranks"][:131]) == 95
    p = Plate(1, 628, "From two frozen source models to one trainable segmentor", photo=True)
    scene(p, b, v)
    profile(p, b, s)
    learn(p)
    for y in [139, 374]:
        p.arrow(252, y, 252, y + 13.7, NAVY, 1.15, 4.1)
    p.finish()
