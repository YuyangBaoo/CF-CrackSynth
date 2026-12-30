"""One screened target scene, the joint objective and the actual edit on the model grid."""

import numpy as np
from common import (
    Plate,
    read,
    S,
    INK,
    MID,
    WHITE,
    DARK,
    NAVY,
    RULE,
    MAJOR,
    TEAL,
    GOLDD,
    pixels,
    shade,
)
from fixed_inputs import study_pair

EXCLUDE = "#233645"
EXTERIOR = "#CDE9E9"
HALO = "#91A5B7"
CORE = "#B54806"


def unet(p, cx, cy, factor, color):
    """Schematic feature resolutions, ResNet-18 encoder and decoder skip paths."""

    def pt(x, y):
        return cx + factor * x, cy + factor * y

    coords = [
        (-70, 0),
        (-56, 12),
        (-42, 24),
        (-28, 36),
        (-14, 48),
        (0, 60),
        (14, 48),
        (28, 36),
        (42, 24),
        (56, 12),
        (70, 0),
    ]
    for j in range(1, 5):
        x, y = coords[j]
        p.arrow(*pt(x + 5.7, y), *pt(-x - 5.7, y), color, 0.9 * factor, 4.1 * factor)
    for j, (x, y) in enumerate(coords):
        if j:
            u, v = coords[j - 1]
            p.line(*pt(u, v), *pt(x, y), color, 1.4 * factor)
        scale = abs(j - 5)
        h = 9 + scale * 4.4
        w = 11 - scale * 0.85
        p.rect(
            *pt(x - w / 2, y - h / 2),
            factor * w,
            factor * h,
            shade(color, 0.98 - 0.082 * scale),
            color,
            0.77 * factor,
        )


def screen(p, tile, v):
    p.text(1, 9, "(a)", 12.4, INK, True)
    p.center(79, 10, "CiF 2928", 11.8, INK, True)
    p.gridmap(tile, 21, 26, 116, MAJOR)
    p.high(21 + 148 * 116 / 256, 26 + 137 * 116 / 256, 80 * 116 / 256, 80 * 116 / 256)
    p.line(138, 84, 157, 84, MID, 1.0)
    p.line(157, 52, 157, 113, MID, 1.0)
    p.circle(157, 84, 1.6, MID)
    for i, t in enumerate(["Ranker", "Teacher"]):
        y = [52, 113][i]
        p.arrow(157, y, 180, y, MID, 1.1, 4.2)
        unet(p, 220, y, 0.47, MID)
        p.center(220, y - 17, t, 10.45, INK, True)
    p.center(220, 10, "Frozen", 11.8, INK, True)
    p.arrow(260, 52, 321, 52, MID, 1.1, 4.2)
    p.arrow(260, 113, 364, 113, MID, 1.1, 4.2)
    rr = read(S / "models/A/cracktree260_to_cif/rank.json")["ranks"]
    assert rr[130]["uid"] == "cif/2928" and len(rr) == 380
    assert rr[130]["eligible"] and sum(int(q["eligible"]) for q in rr[:131]) == 95
    p.center(404, 10, "Rank 131 of 380", 11.8, INK, True)

    def height(z):
        return 35 * z["score"] / rr[0]["score"]

    for k, z in enumerate(rr):
        bar = height(z)
        p.rect(327.5 + k * 0.41, 62 - bar, 0.44, bar, "#94A7B0")
    mid = 327.5 + 130 * 0.41 + 0.2
    p.line(mid, 62, mid, 62 - height(rr[130]), INK, 1.3)
    p.mark(mid, 62 - height(rr[130]) - 5, 2.65, INK, "d")
    p.line(326, 62.5, 484, 62.5, MID, 0.6)
    p.gridmap(
        np.where(v[..., None], pixels(EXTERIOR), pixels(EXCLUDE)), 369, 78, 70, MAJOR
    )
    p.swatch(451, 98, EXTERIOR, "Eligible", 9.9)
    p.swatch(451, 127, EXCLUDE, "Excluded", 9.9)
    p.route([(404, 149), (404, 159), (174, 159), (174, 170)], MID, 1.0, 4)
    xc = 21 + 188 * 116 / 256
    p.line(xc, 26 + 217 * 116 / 256, xc, 142, WHITE, 2.4)
    p.route([(xc, 26 + 217 * 116 / 256), (xc, 159), (62, 159), (62, 170)], MID, 0.94, 4)


def insert(p, r):
    native, edited = r["images"][:2]
    yy, xx = np.s_[137:217, 148:228]
    s = r["support"]
    m = r["core"]
    assert s.sum() == 1348 and m[yy, xx].sum() == 104
    assert np.all(m <= s)
    C = np.where(s[..., None], pixels(HALO), pixels(EXTERIOR))
    C[m] = pixels(CORE)
    C[~r["placement"]] = pixels(EXCLUDE)
    p.text(1, 181, "(b)", 12.4, INK, True)
    for x, t in [
        (62, "Native"),
        (174, "Loss domains"),
        (292, "Inserted"),
        (429, "Row 178, mean RGB"),
    ]:
        p.center(x, 181, t, 11.35, INK, True)
    for a, xc in [(native, 62), (C, 174), (edited, 292)]:
        p.gridmap(a[yy, xx], xc - 44, 197, 88, MAJOR)
    p.center(117, 241, "+", 13.8, INK, True)
    p.arrow(222, 241, 242, 241, MID, 1.2, 4.7)
    for xc in [62, 174, 292]:
        y = 197 + 88 * 40.5 / 80
        left = xc - 44 + (173.5 - 148) * 88 / 80
        right = xc - 44 + (203.5 - 148) * 88 / 80
        p.line(left, y, right, y, WHITE, 1.9)
        p.line(left, y, right, y, DARK, 0.72, [2.8, 1.9])
        p.mark(right, y, 1.72, DARK, "d")
    x1 = 368
    x2 = 496
    X = lambda k: x1 + (k - 173) * (x2 - x1) / 30
    Y = lambda v: 278 - v * 80 / 240
    for k in [0, 100, 200]:
        p.line(x1 - 2, Y(k), x2, Y(k), RULE, 0.5)
        p.right(x1 - 4, Y(k), str(k), 9.35, MID)
    for k in range(173, 204):
        if s[177, k]:
            p.rect(
                X(k - 0.5),
                198,
                X(174) - X(173),
                80,
                shade(CORE if m[177, k] else HALO, 0.49),
            )
    for a, c, j in [(native, NAVY, 0), (edited, GOLDD, 1)]:
        z = a[177].mean(1)
        for k in range(173, 203):
            if not j or s[177, k] or s[177, k + 1]:
                p.line(X(k), Y(z[k]), X(k + 1), Y(z[k + 1]), c, 1.08)
        if j:
            for k in range(173, 204, 2):
                p.circle(X(k), Y(z[k]), 1.5, c, WHITE, 0.34)
    p.line(x1, 198, x1, 278, MID, 0.62)
    p.line(x1, 278, x2, 278, MID, 0.62)
    for k in [173, 188, 203]:
        p.line(X(k), 278, X(k), 281, MID, 0.62)
        p.center(X(k), 288, str(k + 1), 9.25, MID)
    p.center(432, 300, "Column", 9.5, MID)
    p.swatch(35, 313, EXTERIOR, "Exterior", 10.3, MAJOR)
    p.swatch(145, 313, HALO, "Halo", 10.3)
    p.swatch(240, 313, CORE, "Core", 10.3)
    for i, (c, t) in enumerate([(NAVY, "Native"), (GOLDD, "Inserted")]):
        x = 349 + i * 76
        p.line(x, 313, x + 16, 313, c, 1.1)
        if i:
            p.circle(x + 8, 313, 1.8, c)
        p.text(x + 21, 313, t, 10.3, INK)


def train(p, tile, r):
    p.text(1, 339, "(c)", 12.4, INK, True)
    p.center(219, 339, "Shared U-Net", 12, TEAL, True)
    for offset in [6, 3, 0]:
        p.rect(20 + offset, 364 - offset, 41, 41, WHITE, NAVY, 0.86)
    p.center(40, 384, "x, y", 13.3, NAVY, True, italic=True)
    p.center(42, 417, "Source", 10.35, INK, True)
    p.img(tile, 18, 437, 48, frame=RULE)
    p.center(42, 495, "Native", 10.35, INK, True)
    p.img(r["images"][1], 86, 437, 48, frame=RULE)
    p.center(110, 495, "Inserted", 10.35, INK, True)
    p.route([(69, 382), (112, 382), (112, 404), (142, 404)], NAVY, 1.15, 4.2)
    p.route([(42, 434), (42, 427), (142, 427), (142, 412), (148, 412)], MID, 1.0, 3.8)
    p.line(110, 434, 110, 427, MID, 1.0)
    p.circle(110, 427, 1.5, MID)
    unet(p, 223, 401, 1, TEAL)
    p.line(297, 401, 316, 401, MID, 1.05)
    p.line(316, 369, 316, 474, MID, 1.05)
    p.circle(316, 401, 1.75, MID)
    for y, tag, label in [
        (369, "", "Source loss"),
        (411, "q", "Native loss"),
        (474, "p", "Insertion loss"),
    ]:
        if tag:
            p.arrow(316, y, 343, y, MID, 1.0, 4.1)
        if tag:
            p.center(354, y, tag, 13, INK, True, italic=True)
            p.arrow(365, y, 396, y, MID, 1.0, 4.1)
        else:
            p.arrow(316, y, 396, y, MID, 1.05, 4.2)
        p.text(403, y, label, 11, INK, True)
    p.line(354, 422, 354, 463, TEAL, 1.18)
    p.circle(354, 443, 1.88, TEAL)
    p.arrow(354, 443, 396, 443, TEAL, 1.08, 4.0)
    p.text(403, 443, "Pairing loss", 11, TEAL, True)
    p.line(16, 326, 494, 326, MAJOR, 0.78, [3.2, 3.2])


def draw():
    r = study_pair()
    tile = r["images"][0]
    p = Plate(
        1, 508, "Screening, placement and shared training on CiF 2928", photo=True
    )
    screen(p, tile, r["placement"])
    insert(p, r)
    train(p, tile, r)
    p.finish()
