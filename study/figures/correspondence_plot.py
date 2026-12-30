"""Show the permutation operation on two measured scores and summarize all pairs."""

import numpy as np
from common import (
    pixels,
    palette,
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


def fields(p, rec):
    with np.load(DRAWDIR / "scores_29.npz", allow_pickle=False) as maps:
        for j, k in enumerate(("q", "p")):
            base = maps[k]
            assert base.shape == (256, 256)
            x = 54 + 203 * j
            y = 23
            scale = 145
            p.panel(9, "ab"[j], ["Native", "Inserted"][j], x - 9, 163)
            values = (np.log10(np.maximum(base, 1.0e-5)) + 5) / 5
            colors = np.array([pixels(palette(i / 255)) for i in range(256)])
            img = colors[np.clip(np.rint(values * 255), 0, 255).astype("uint8")]
            p.gridmap(img, x, y, scale, MAJOR)
            for a, (xx, yy) in enumerate(rec["xy"]):
                assert base[yy, xx] == rec[k][a]
                tx = x + (xx + 0.5) * scale / 256
                ty = y + (yy + 0.5) * scale / 256
                c = (TEAL, GOLDD)[a]
                lx, ly = tx - 19, ty + (-26 if a == 0 else 26)
                p.line(lx, ly, tx, ty, WHITE, 2.3)
                p.line(lx, ly, tx, ty, c, 0.96)
                p.circle(tx, ty, 3.2, None, WHITE, 1.8)
                p.circle(tx, ty, 3.2, None, c, 0.83)
                p.circle(lx, ly, 7.4, c, WHITE, 0.65)
                p.center(lx, ly, "AB"[a], 9.8, WHITE, True)
    p.center(459, 28, "Score", 10.75, INK, True)
    p.colorbar(431, 43, 9, 111, vertical=True)
    p.rect(431, 43, 9, 111, None, MAJOR, 0.5)
    for i, t in enumerate(["1", "0.1", "0.01", "0.001", "0.0001", "≤0.00001"]):
        p.line(440, 43 + i * 22.2, 444, 43 + i * 22.2, MID, 0.65)
        p.text(447, 43 + i * 22.2, t, 9.75, INK)


def links(p, i, x, ex):
    p.panel(206, "cd"[i], ["Same locations", "Exchanged locations"][i], x, 236)
    l, r = x + 61, x + 175
    for u, t in [(l - 15, "Native"), (r + 15, "Inserted")]:
        p.center(u, 233, t, 11.25, INK, True)
    ys = [260, 300]
    for j, y in enumerate(ys):
        c = [TEAL, GOLDD][j]
        for a, score, sg in [(l, ex["q"][j], -1), (r, ex["p"][j], 1)]:
            label = num(score * 1000, 3) if score >= 1e-6 else "<0.001"
            f = p.right if sg == -1 else p.text
            f(a + sg * 13, y, label, 10.75, INK)
            p.circle(a, y, 8, c)
            p.center(a, y, "AB"[j], 10, WHITE, True)
    for j, y in enumerate(ys):
        t = ys[1 - j if i else j]
        k = 3.5 * (-1) ** j if i else 0
        if i and j:
            p.line(l + 10, y + k, r - 10, t - k, WHITE, 4.5)
        p.arrow(l + 10, y + k, r - 10, t - k, [TEAL, GOLDD][j], 1.5, 5.8)
    value = 1000 * ex[("aligned", "crossed")[i]]
    p.center(x + 118, 331, "Cost    " + num(value, 3), 12.25, INK, True)
    p.route(
        [(x + 118, 342), (x + 118, 361), (168 if i == 0 else 336, 361)], MID, 0.9, 4.4
    )


def all_settings(p):
    table = rows(F / "bounds.csv")
    p.line(1, 383, 503, 383, MAJOR, 0.6, [3.5, 3])
    p.center(252, 408, "Attained cost reduction (%)", 12.4, INK, True)
    p.swatch(185, 431, GOLD, "Insert", 10.8)
    p.swatch(270, 431, TEAL, "Paired", 10.8)
    for j, t in enumerate(["Real-only", "Archived", "CiF", "DeepCrack"]):
        p.right(67, 490 + j * 38, t, 11.05, INK)
    for i, (domain, label) in enumerate([("outside", "Exterior"), ("lift", "Core")]):
        x = 76 + 218 * i
        p.panel(455, "ef"[i], label, x - 5, 196, sz=11.95)
        scale = axis(p, x, x + 168, 470, 623, [0, 25, 50, 75, 100], digits=0)
        p.line(x, 623, x + 168, 623, MID, 0.65)
        for j, series in enumerate("ABCD"):
            for off, (arm, c) in enumerate([("v6_unlinked", GOLD), ("v6", TEAL)]):
                z = choose(table, series=series, arm=arm, term=domain)
                avg, lo, obs = [float(z[k]) for k in ["average", "low", "observed"]]
                f = 100 * (avg - obs) / (avg - lo)
                assert abs(f - 100 * float(z["fraction"])) < 1e-8
                y = 484 + 38 * j + 12.3 * off
                p.rect(x, y - 5, scale(f) - x, 10, c)
                p.text(scale(f) + 4, y, num(f, 2), 10.1, INK)


def draw():
    rec = read(DRAWDIR / "worked.json")
    assert rec["n"] == 62225 and rec["xy"] == [[147, 128], [226, 139]]
    u, v = np.array(rec["q"]), np.array(rec["p"])
    assert np.isclose(rec["aligned"], np.mean(abs(u - v)))
    assert np.isclose(rec["crossed"], np.mean(abs(u - v[::-1])))
    assert np.isclose(rec["mean"], np.mean(abs(u[:, None] - v[None, :])))
    p = Plate(
        2, 647, "Pairing two exterior locations and averaging over all assignments"
    )
    fields(p, rec)
    t = "Scores and costs in (c) and (d)  (× 0.001)"
    p.center(252, 181, t, 10.7, MID)
    links(p, 0, 5, rec)
    links(p, 1, 263, rec)
    p.center(
        252, 361, "Permutation mean    " + num(rec["mean"] * 1000, 3), 12.2, INK, True
    )
    all_settings(p)
    p.finish()
