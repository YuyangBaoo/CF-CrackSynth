"""Diagnose a real pair by its known edit locations and the network's three score grids."""
from graphic import *
from scipy.special import expit

A1 = "#FFBC3E"
B1 = "#3DD1E0"
JOIN = "#F67292"
FG = "#FAFFF9"


def score(z):
    x = expit(z)
    base = pixels(DARK).astype("f4")
    return np.rint(base + (pixels(FG) - base) * x[..., None]).astype("u1")


def draw():
    with np.load(L / "carrier_maps.npz", allow_pickle=False) as m:
        i = m["overlaps"].argmax()
        assert len(m["slots"]) == 12 and m["slots"][i] == 371
        a, b = m["known"]
        top = score(m["base"])
        z, w = m["responses"]
        full = int(m["n_crack"])
        outside, twice = int(m["outside"]), int(m["agreed"])
        assert (full, outside, twice, int(m["other"])) == (606, 578, 156, 17)
        assert (a.sum(), b.sum(), (a & b).sum()) == (1971, 849, m["overlaps"][i])
    region = np.s_[36:236, 28:228]
    # This square contains the entire inserted cores. It is identical for all panels.
    assert a[region].sum() == a.sum() and b[region].sum() == b.sum()
    note = ("Numerical model responses to CFD 094 (Shi et al., 2016) and the two generated "
            "insertion cores. CrackLS315 source, seed 0, destination-specific pair 371. "
            "No provider photograph or reference mask is shown.")
    p = Plate(2, 488, "What do the two insertions tell us about a crack?", photo=note)

    def panel(x, y, size, letter, title, data):
        p.panel(y - 12, letter, title, x, size, 12.05)
        p.gridmap(data[region], x, y, size)

    def pointer(x, y, size):
        # Same cell in three score maps, at original coordinates (185,131).
        i, j = 131, 185
        assert not (a[i,j] or b[i,j]) and min(z[i,j], w[i,j]) > 8
        u, v = x + size*(j+.5-28)/200, y + size*(i+.5-36)/200
        p.arrow(u + 11.4, v - 23, u + 1.4, v - 3.2, "#FDFDFB", 1.23, 5.2)

    panel(3, 96, 135, "a", "Unedited score", top)
    pointer(3, 96, 135)
    p.center(70.5, 65, "CFD 094", 11.45, MID, True)
    for j, (mask, color, field) in enumerate([(a, A1, z), (b, B1, w)]):
        y = 22 + j * 178
        letter = "AB"[j]
        overlay = top.copy()
        overlay[mask] = pixels(color)
        panel(167, y, 150, "bc"[j], "Inserted core " + letter, overlay)
        panel(351, y, 150, "de"[j], "Score after " + letter, score(field))
        pointer(351, y, 150)
        p.route([(140, 163.5), (152, 163.5), (152, y + 75), (164, y + 75)], NAVY, 1.1, 4.9)
        p.arrow(320, y + 75, 348, y + 75, NAVY, 1.1, 4.9)
    # Common score scale for the unedited and edited images.
    for j in range(128):
        lo = pixels(DARK).astype("f4")
        color = "#%02x%02x%02x" % tuple(np.rint(lo + (pixels(FG)-lo) * (j / 127)).astype("u1"))
        p.rect(22.5 + j*.75, 241, .99, 6.2, color)
    p.rect(22.5, 241, 96, 6.2, None, MAJOR, .43)
    p.center(12, 244, "0", 10.5, MID)
    p.center(129, 244, "1", 10.5, MID)
    p.center(70.5, 266, "Shared U-Net", 11.4, INK, True)
    p.center(70.5, 281, "Image inputs only", 11.2, MID)
    p.line(3, 361, 501, 361, RULE, .62)
    p.panel(375, "f", "Allowed labels", 3, 175, 12.2, "left")
    # Merge only the two known insertion cores. Expand this detail to make the overlap visible.
    pix = gridcolor(a | b, WHITE, DARK)
    pix[a] = pixels(A1)
    pix[b] = pixels(B1)
    pix[a & b] = pixels(JOIN)
    p.gridmap(pix[79:169, 54:208], 3, 386, 166)
    p.center(229, 393, "Location", 11.2, MID, True)
    p.center(358, 393, "(View A, View B)", 11.2, MID, True)
    p.right(498, 393, "Full grid", 11.2, MID, True)
    p.line(185, 402, 500, 402, RULE, .75)
    for j, (label, mask, color, pairs) in enumerate([
        ("Outside both", ~(a | b), DARK, [(0, 0), (1, 1)]),
        ("A only", a & ~b, A1, [(1, 0), (1, 1)]),
        ("B only", b & ~a, B1, [(0, 1), (1, 1)]),
        ("Both", a & b, JOIN, [(1, 1)])]):
        v = 414 + j * 20.7
        p.swatch(190, v, color, label, 11.55)
        for t, pair in enumerate(pairs):
            u = 300 + (t if len(pairs) > 1 else 1) * 89
            for k, value in enumerate(pair):
                p.circle(u + k * 24, v, 4.7, TEAL if value else WHITE, TEAL, 1.12)
        if len(pairs) == 2:
            p.center(356.5, v, "or", 10.7, MID, italic=True)
        p.right(497, v, format(mask.sum(), ","), 11.3, INK)
    for x, val, name in [(293, True, "Crack"), (388, False, "Background")]:
        p.circle(x, 375, 4.3, TEAL if val else WHITE, TEAL, 1.1)
        p.text(x + 10, 375, name, 10.9, INK)
    p.finish()


if __name__ == "__main__":
    draw()
