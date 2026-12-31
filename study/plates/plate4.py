"""One set of fitted starts, two predeclared contrasts and an explanatory comparison.
The count panel does not imply independence of the fits or surveys.
"""

from graphic import (
    INK,
    LIGHT,
    MID,
    MIXED,
    REAL,
    RULE,
    SOFT,
    WHITE,
    Path,
    Plate,
    linear,
    np,
    num,
    read,
    rows,
)

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "control_checks" / "results"
keys = [
    ("PD", "Paired − Direct", "o", REAL),
    ("PS", "Paired − Shuffled", "s", MIXED),
    ("PC", "Paired − Confidence", "d", "#9E4140"),
]


def rule(p, x0, x1, y0, y1, lo, hi, ticks):
    x = linear(x0, x1, lo, hi)
    for t in ticks:
        color = MID if t == 0 else SOFT
        p.line(x(t), y0, x(t), y1, color, 0.78 if t == 0 else 0.55, [3, 2] if t == 0 else None)
        p.line(x(t), y1, x(t), y1 + 3, MID, 0.7)
        p.center(x(t), y1 + 11, num(t, 0 if t == round(t) else 1), 10.75, INK)
    p.line(x0, y1, x1, y1, MID, 0.8)
    return x


def interval(p, x, y, e, lo, hi, k, s=3.6):
    _, _, marker, color = keys[k]
    assert lo <= e <= hi
    for z in [lo, hi]:
        p.line(x(z), y - 2.7, x(z), y + 2.7, color, 1)
    p.line(x(lo), y, x(hi), y, color, 1.25)
    p.mark(x(e), y, s, color, marker, WHITE, 0.4)


def figure():
    total = read(RESULTS / "photographs.json")
    data = rows(RESULTS / "matched.csv")
    starts = ("cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack")
    labels = ("CrackTree260", "CRACK500", "CrackLS315", "CFD", "S2DS")
    runs = {(t["dataset"], t["source"], int(t["seed"])): t for t in data}
    assert len(runs) == len(data) == 90
    p = Plate(
        4, 608, "Which controls does paired training outperform at equal false-positive rates?"
    )
    for k, ((name, lab, s, c), loc) in enumerate(zip(keys, [49, 179, 332])):
        p.key(loc, 10, s, c, lab, 11.95)
    p.text(3, 36, "Training source", 11.55, INK, True)
    for d, (title, xx, field) in enumerate(zip(("Bridge", "Masonry"), (94, 307), ("bridge", "uk"))):
        p.panel(36, "ab"[d], title, xx, 190, 12.5)
        x = rule(p, xx, xx + 190, 50, 233, -3.10, 5.30, range(-3, 6))
        for j, (src, label) in enumerate(zip(starts, labels)):
            y = 68 + 36.45 * j
            if not d:
                p.text(3, y, label, 11.45)
            for k, (key, *_) in enumerate(keys):
                z = np.array([float(runs[field, src, n][key]) for n in range(3)])
                interval(p, x, y + 9.7 * (k - 1), z.mean(), z.min(), z.max(), k, 3.5)
    p.center(295, 264, "Recall difference (percentage points)", 11.3)
    p.line(2, 278, 502, 278)
    p.panel(292, "c", "Mean across bridge and masonry surveys", 3, 492, 12.5, align="left")
    p.right(500, 292, "97.5% intervals", 10.9, MID)
    x = rule(p, 149, 495, 306, 418, -1.65, 3.25, [-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5, 3])
    for i, (kind, label) in enumerate(
        [
            ("interval975", "Photos"),
            ("seeds_within_source", "Photos and seeds"),
            ("sources_and_seeds", "Photos, seeds and sources"),
        ]
    ):
        y = 325 + 37.5 * i
        p.text(3, y, label, 11.35, INK, False, limit=141)
        for k, (key, *_) in enumerate(keys):
            row = total[key]
            point = np.mean([float(v[key]) for v in data if v["dataset"] in ("bridge", "uk")])
            assert abs(point - row["point"]) < 1.0e-8
            interval(p, x, y + 10 * (k - 1), row["point"], *row[kind], k, 3.5)
    p.center(321.5, 449, "Recall difference (percentage points)", 11.3)
    p.line(2, 462, 502, 462)
    p.panel(477, "d", "Paired wins against", 3, 215, 12.5, align="left")
    kinds = [
        ("o", REAL, "Direct only"),
        ("d", "#9E4140", "Confidence only"),
        ("^", INK, "Both"),
        ("x", LIGHT, "Neither"),
    ]
    for x, (shape, color, meaning) in zip([155, 244, 359, 428], kinds):
        if shape == "x":
            p.line(x - 3.1, 477, x + 3.1, 477, color, 1.12)
            p.text(x + 9, 477, meaning, 10.9)
        else:
            p.key(x, 477, shape, color, meaning, 10.9)
    pos = [124, 207, 290, 373, 456]
    for xx, label in zip(pos, labels):
        p.center(xx, 499, label, 10.9, INK, True, limit=80)
        p.line(xx - 37.5, 507, xx + 37.5, 507, RULE, 0.6)
    datasets = [
        ("bridge", "Bridge"),
        ("uk", "Masonry"),
        ("tunnel", "CTCD"),
        ("sz", "SZCrack"),
        ("concrete", "Concrete400"),
        ("distress", "Pavement"),
    ]
    for j, (field, lab) in enumerate(datasets):
        y = 517 + 15.9 * j
        if j in [2, 4]:
            p.line(2, y - 8, 501, y - 8, SOFT, 0.5)
        p.text(3, y, lab, 10.95, INK)
        for s, x in zip(starts, pos):
            for k in range(3):
                q = runs[field, s, k]
                test = float(q["PD"]) > 0, float(q["PC"]) > 0
                idx = {(True, False): 0, (False, True): 1, (True, True): 2, (False, False): 3}[test]
                shape, color, _ = kinds[idx]
                a = x + (k - 1) * 21.2
                if idx == 3:
                    p.line(a - 3.1, y, a + 3.1, y, color, 1.12)
                else:
                    p.mark(a, y, 3.05 if idx < 2 else 3.7, color, shape)
    p.finish()


if __name__ == "__main__":
    figure()
