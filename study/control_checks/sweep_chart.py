"""Draw the three partial-interval exceptions. Read only the public restricted archive."""

import argparse
import io
import sys
from pathlib import Path

import numpy as np
from allowance_sweep import endpoints
from contrast_check import read_archive, rows


def data(root, archives, results):
    sys.path.insert(0, str(root.resolve()))
    from probe_stability import expand

    selected = [t for t in rows(results / "allowance.csv") if float(t["joint_sup_pp"]) > 0]
    assert [(t["panel"], t["match"]) for t in selected] == [
        ("tunnel", x) for x in ("2_0", "3_0", "3_2")
    ]
    with read_archive(root, archives / "restricted15.zip") as a:
        for t in selected:
            b, g = int(t["negatives"]), int(t["positives"])
            panels = t["panel"]
            f = t["match"]
            curves = []
            for name in ["union", "direct", "union_self"]:
                cv = expand(io.BytesIO(a.read(f"sealed/{panels}/{f}/{f}_{name}.npz")))
                curves.append((cv.n.astype("i8") * 200, cv.p.astype("i8")))
            # Preserve every vertical step. No interior segment can contain a switch
            # between the two control curves on these three particular traces.
            assert int(t["full_crossings"]) == 0
            z = np.unique(
                np.concatenate(([b, 2 * b], *[x[(b < x) & (x < 2 * b)] for x, y in curves]))
            )
            grid = np.repeat(z, 2)[1:]
            v = np.empty(len(grid))
            for i, side in enumerate(["right", "left"]):
                d, c = endpoints(curves, grid[i::2], side)
                v[i::2] = np.minimum(d, c) * 100 / g
            assert abs(max(v) - float(t["joint_sup_pp"])) < 1e-8
            print(f, t["source"], min(v), max(v), len(v))
            yield grid / (2 * b), v


def render(root, archives, results, output):
    import os

    output.mkdir(exist_ok=True, parents=True)
    os.environ["CP_OUT"] = str(output)
    sys.path.insert(0, str(root.resolve() / "plates"))
    import pymupdf as fitz
    from graphic import INK, MID, REAL, SOFT, WHITE, Plate, linear, num

    traces = list(data(root, archives, results))
    fig = Plate("Sweep", 175, "Paired recall minus the better control on CTCD", w=464)
    labels = ["CrackLS315, seed 0", "CFD, seed 0", "CFD, seed 2"]
    colors = [REAL, "#A8443B", "#785916"]
    fig.text(0, 10, "Paired minus the better control (percentage points)", 10, b=True)
    fig.text(464, 10, "CTCD", 10, b=True, align="right")
    limits = [(-0.3, 0.6, 0.2), (-0.35, 0.1, 0.1), (-1.3, 0.15, 0.4)]
    for j, ((z, v), label, color, (lo, hi, by)) in enumerate(zip(traces, labels, colors, limits)):
        x = linear(26 + 157 * j, 140 + 157 * j, 0.5, 1.0)
        y = linear(137, 37, lo, hi)
        assert lo <= v.min() and v.max() <= hi, (label, v.min(), v.max())
        fig.text(x(0.75), 28, label, 9.6, b=True, align="center")
        for tick in [0.50, 0.75, 1.0]:
            fig.line(x(tick), y(lo), x(tick), y(hi), SOFT, 0.45)
            fig.text(x(tick), 149, num(tick, 2), 9.15, align="center", color=MID)
        for tick in np.arange(-12, 12) * by:
            if lo - 1e-6 <= tick <= hi + 1e-6:
                fig.line(
                    x(0.5),
                    y(tick),
                    x(1),
                    y(tick),
                    INK if tick == 0 else SOFT,
                    0.7 if tick == 0 else 0.45,
                )
                fig.text(x(0.5) - 4, y(tick), num(tick, 1), 9.15, align="right", color=MID)
        fig.poly(list(zip(x(z), y(v))), color=color, lw=0.83, close=False)
        for i in (0, len(v) - 1):
            fig.circle(x(z[i]), y(v[i]), 1.9, color, WHITE, 0.35)
    fig.text(232, 169, "Pixel false-positive rate (%)", 10, align="center")
    fig.c.showPage()
    fig.c.save()
    with fitz.open(fig.o) as doc:
        for name, dpi in [("sweep.png", 450), ("sweep_preview.png", 155)]:
            doc[0].get_pixmap(dpi=dpi).save(output / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--archives", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    render(args.study, args.archives, args.results, args.out)
