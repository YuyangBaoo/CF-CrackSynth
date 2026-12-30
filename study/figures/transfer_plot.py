"""Matrices keep absolute scores separate from the two comparisons."""

from common import (
    INK,
    MAJOR,
    MID,
    NAVY,
    ORIG,
    RULE,
    SOFT,
    TEAL,
    WHITE,
    D,
    Plate,
    axis,
    ci,
    find,
    num,
    palette,
    rows,
    sign,
    tshort,
    uv,
)


def draw():
    p = Plate(
        3,
        586,
        "Historical transfers from real-only starts at a common false-positive rate",
    )
    q = {
        (r["source"], r["target"], r["arm"]): float(r["r1"]) * 100
        for r in rows(ORIG / "A/direction.csv")
    }
    stats = {
        (r["slice"], r["name"], r["second"]): r
        for r in rows(ORIG / "A/paired.csv")
        if r["first"] == "v6" and r["group"] == "parent"
    }
    p.center(252, 11, "Recall at 1% pixel FPR (%)", 12.55, INK, True)
    p.text(5, 46, "Source", 9.8, MID, True)
    p.arrow(20, 56, 20, 71, MID, 0.9, 3.8)
    p.text(57, 29, "Target", 9.9, MID, True)
    p.arrow(91, 29, 111, 29, MID, 0.9, 3.8)
    h = 22.4
    d = 27.85
    for j, (m, title) in enumerate(zip(uv, ["Hard", "Insert", "Paired"])):
        x = 56 + j * 152
        p.panel(49, "abc"[j], title, x, d * 5, 11.85)
        for k, t in enumerate(D):
            p.center(x + (k + 0.5) * d, 67, tshort[t], 9.15, INK)
        for i, s in enumerate(D):
            y = 77 + i * h
            if not j:
                p.right(x - 6, y + h / 2, tshort[s], 10.0, INK)
            for k, t in enumerate(D):
                a = x + k * d
                if s == t:
                    p.line(a + 4, y + h - 3.5, a + d - 4, y + 3.5, RULE, 0.8)
                    continue
                val = q[s, t, m]
                f = val / 70
                assert 0 <= f <= 1
                p.rect(a + 0.32, y + 0.32, d - 0.64, h - 0.64, palette(f))
                p.center(
                    a + d / 2,
                    y + h / 2,
                    num(val),
                    9.62,
                    WHITE if f >= 0.657 else INK,
                    False,
                    d - 1,
                )
        av = 100 * float(find("A", arm=m)["r1"])
        if not j:
            p.right(50, 203, "Mean", 10.4, MID, True)
        p.center(x + 2.5 * d, 203, f"{av:.3f}%", 10.9, INK, True)
    x0 = 123
    p.colorbar(x0, 218, 252, 6)
    p.rect(x0, 218, 252, 6, None, MAJOR, 0.4)
    for i in range(0, 71, 10):
        p.center(x0 + i * 3.6, 233, str(i), 9.25, INK)
    p.center(
        252,
        256,
        "Recall change (percentage points)",
        12.25,
        INK,
        True,
    )
    a = 131
    end = 276
    k = 336
    fin = 481
    p.panel(277, "d", "Paired − Hard", a - 4, 158, 11.35)
    p.panel(277, "e", "Paired − Insert", k - 4, 158, 11.35)
    p.center(30, 277, "Source", 10.5, INK, True)
    p.center(87, 277, "Target", 10.5, INK, True)
    p.arrow(53, 277, 64, 277, MID, 0.9, 3.7)
    y0 = 290
    step = 11.95
    bottom = y0 + 21 * step
    for i, s in enumerate(D):
        y = y0 + (4 * i + 2) * step
        p.center(30, y, tshort[s], 10.2, INK, True)
        if i:
            p.line(6, y - 2 * step, 496, y - 2 * step, SOFT, 0.57)
        for j, t in enumerate([x for x in D if x != s]):
            p.center(87, y + (j - 1.5) * step, tshort[t], 9.7, MID)
    p.line(6, y0 + 20 * step, 496, y0 + 20 * step, MAJOR, 0.73)
    p.center(57, y0 + 20.56 * step, "Mean", 10.5, INK, True)
    for lx, ux, ticks, ref, c, sym in [
        (a, end, [-8, 0, 8, 16, 24, 32], "H", NAVY, "o"),
        (k, fin, [-0.4, -0.2, 0, 0.2, 0.4, 0.6], "v6_unlinked", TEAL, "s"),
    ]:
        sc = axis(p, lx, ux, y0, bottom + 2, ticks, digits=0 if ref == "H" else 1)
        p.line(lx, bottom + 2, ux, bottom + 2, MID, 0.68)
        for i, s in enumerate(D):
            for j, t in enumerate([x for x in D if x != s]):
                z = stats["direction", s + "_to_" + t, ref]
                assert (
                    ticks[0]
                    <= 100 * float(z["lo95"])
                    <= 100 * float(z["hi95"])
                    <= ticks[-1]
                )
                y = y0 + step * (4 * i + j + 0.5)
                v = ci(p, sc, y, z, c, sym, 2.55, 0.96, 2.52, edge=None)
                assert abs(q[s, t, "v6"] - q[s, t, ref] - v) < 1e-9
        rec = stats["all", "all", ref]
        est = ci(p, sc, y0 + 20.56 * step, rec, c, "d", 3.3, 1.33, 3.1, edge=None)
        p.center(
            (lx + ux) / 2,
            572,
            f"{sign(est, 3)}   ({num(100 * float(rec['lo95']), 3)}, {num(100 * float(rec['hi95']), 3)})",
            10.65,
            c,
            True,
        )
    p.finish()
