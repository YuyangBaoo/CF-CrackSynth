# -*- coding: utf-8 -*-
"""Shared style for CF-CrackGuard manuscript figures (Fig. 1, Fig. 2, ...).

Physical-size WYSIWYG: figsize equals the printed size, all font sizes are
true printed points. Color dictionary is shared across Figs. 1-9.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "svg.fonttype": "none",
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "axes.linewidth": 0.8,
    # keep each thumbnail as its own full-resolution image in vector output
    "image.composite_image": False,
})

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

COLORS = {
    "ours":      "#D55E00",
    "promote":   "#009E73",
    "suppress":  "#D55E00",
    "I0":        "#0072B2",
    "Iplus":     "#E69F00",
    "mask":      "#CC79A7",
    "baseline":  "#B0B0B0",
    "csf":       "#000000",
    "ink":       "#262626",
    "ink2":      "#737373",
    "edge":      "#4D4D4D",
    "flow":      "#333333",
    "box_bg":    "#FAFAFA",
    "box_bg2":   "#EFEFEF",
    "pool_bg":   "#E8E8E8",
    "lockband":  "#F2F2F2",
}


def rounded_box(ax, rect, fc, ec, lw=0.75, r=12, ls="-", zorder=2):
    """rect = (x0, y0, x1, y1) in data coords."""
    x0, y0, x1, y1 = rect
    ax.add_patch(FancyBboxPatch(
        (x0 + r, y0 + r), x1 - x0 - 2 * r, y1 - y0 - 2 * r,
        boxstyle=f"round,pad={r}", facecolor=fc, edgecolor=ec,
        linewidth=lw, linestyle=ls, zorder=zorder, mutation_aspect=1.0))


def sarrow(ax, p0, p1, lw=1.3, color=COLORS["flow"], rad=0.0, zorder=5,
           mutation=10, ls="-", alpha=1.0, shrinkA=0, shrinkB=0):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=mutation,
                        linewidth=lw, color=color, zorder=zorder, linestyle=ls,
                        alpha=alpha, shrinkA=shrinkA, shrinkB=shrinkB,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)
    return a


def elbow_arrow(ax, pts, lw=1.3, color=COLORS["flow"], zorder=5, mutation=10,
                r=16):
    """Orthogonal flow polyline with rounded corners and one arrowhead."""
    import numpy as _np
    from matplotlib.path import Path

    verts, codes = [pts[0]], [Path.MOVETO]
    for i in range(1, len(pts) - 1):
        p_prev, p, p_next = map(_np.array, (pts[i - 1], pts[i], pts[i + 1]))
        d_in = p - p_prev
        d_out = p_next - p
        r_i = min(r, _np.hypot(*d_in) / 2, _np.hypot(*d_out) / 2)
        verts.append(tuple(p - d_in / _np.hypot(*d_in) * r_i))
        codes.append(Path.LINETO)
        verts.append(tuple(p))
        codes.append(Path.CURVE3)
        verts.append(tuple(p + d_out / _np.hypot(*d_out) * r_i))
        codes.append(Path.CURVE3)
    verts.append(pts[-1])
    codes.append(Path.LINETO)
    a = FancyArrowPatch(path=Path(verts, codes), arrowstyle="-|>",
                        mutation_scale=mutation, linewidth=lw, color=color,
                        zorder=zorder, fill=False, capstyle="round")
    ax.add_patch(a)
    return a


def place_thumb(ax, rect, path, edgecolor=COLORS["edge"], lw=1.0, zorder=3):
    """Thumbnail with border; missing file -> dashed placeholder, never crash."""
    x0, y0, x1, y1 = rect
    p = Path(path)
    if p.exists():
        im = np.asarray(Image.open(p).convert("RGB"))
        ax.imshow(im, extent=(x0, x1, y0, y1), aspect="auto", zorder=zorder,
                  interpolation="bilinear")
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                   edgecolor=edgecolor, lw=lw, zorder=zorder + 1))
    else:
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0,
                                   facecolor="#EEEEEE", edgecolor="#999999",
                                   lw=0.8, ls="--", zorder=zorder))
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, p.name, fontsize=6,
                ha="center", va="center", color="#777777", zorder=zorder + 1)


def multicolor_text(fig, ax, x, y, segments, fontsize=6.5, ha="center",
                    va="center", zorder=6, weight=None):
    """Single-line text whose segments carry individual colors.

    segments = [(string, color), ...]; x, y in ax data coords.
    Measures each segment with the renderer, then lays the line out so the
    whole line is anchored per `ha`.
    """
    renderer = fig.canvas.get_renderer()
    widths = []
    for s, _c in segments:
        t = ax.text(0, 0, s, fontsize=fontsize, alpha=0)
        bb = t.get_window_extent(renderer=renderer)
        widths.append(bb.width)
        t.remove()
    total = sum(widths)
    x_disp, y_disp = ax.transData.transform((x, y))
    if ha == "center":
        cur = x_disp - total / 2
    elif ha == "right":
        cur = x_disp - total
    else:
        cur = x_disp
    for (s, c), w in zip(segments, widths):
        xd, yd = ax.transData.inverted().transform((cur, y_disp))
        ax.text(xd, yd, s, fontsize=fontsize, color=c, ha="left", va=va,
                zorder=zorder, fontweight=weight)
        cur += w
