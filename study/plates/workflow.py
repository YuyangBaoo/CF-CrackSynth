"""Paired insertion, single-image inference and the effect of changing a cutoff.

Run through build.py so the input manifest is checked. The training paths
are diagrams. Score maps, insertion cores and decisions are measured arrays.
"""

import base64
import hashlib
import html
import io
import json
import math
import os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path as P
from zipfile import ZipFile

import numpy as np
import pymupdf as fitz
from graphic import UK
from graphic import A as OUT
from graphic import L as PLATES
from PIL import Image
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from scipy.special import expit

# Distinct font names leave the other five drawing routines untouched.
if os.getenv("CP_LIBERATION"):
    font_dir = P(os.environ["CP_LIBERATION"]).expanduser()
    names = ["LiberationSerif-" + t + ".ttf" for t in ("Regular", "Bold", "Italic", "BoldItalic")]
else:
    font_dir = P(os.getenv("CP_FONTS", "C:/Windows/Fonts")).expanduser()
    names = ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"]
for tag, name in zip(("T", "TB", "TI", "TBI"), names, strict=True):
    fm.registerFont(TTFont(tag, str(font_dir / name)))


def digest(p):
    return hashlib.sha256(P(p).read_bytes()).hexdigest()


def rgba(hex):
    return np.frombuffer(bytes.fromhex(hex[1:]), np.uint8)


def width(t, sz, font):
    return fm.stringWidth(t, font, sz)


INK = "#142931"
SLATE = "#415C68"
WHITE = "#FFFFFF"
TEAL = "#047A82"


def fmt(x):
    return ("%.4f" % x).rstrip("0").rstrip(".") or "0"


def attr(s):
    return html.escape(str(s), quote=True)


class Sheet:
    def __init__(self, name, W, H, title, desc):
        self.name = name
        self.W = W
        self.H = H
        self.c = canvas.Canvas(
            str(OUT / (name + ".pdf")),
            pagesize=(W, H),
            pageCompression=1,
            invariant=1,
            initialFontName="T",
            initialFontSize=10,
        )
        self.c.setTitle(title)
        self.c.setSubject(desc)
        self.c.setAuthor("Y. Bao et al.")
        self.s = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{W}pt" height="{H}pt" viewBox="0 0 {W} {H}" role="img"><title>{attr(title)}</title><desc>{attr(desc)}</desc>',
        ]
        self.ntext = 0
        self.images = []
        self.alltext = []
        self.names = []
        self.box(0, 0, W, H, WHITE)

    @contextmanager
    def group(self, name):
        assert name not in self.names
        self.names.append(name)
        self.s.append(f'<g id="{attr(name)}">')
        try:
            yield
        finally:
            self.s.append("</g>")

    def text(self, x, y, t, sz=10, f=None, col=INK, align="mid", space=None):
        f = f or "T"
        t = str(t)
        face = fm.getFont(f).face
        if not all(ord(q) in face.charToGlyph for q in t):
            raise ValueError((f, t, [q for q in t if ord(q) not in face.charToGlyph]))
        w = width(t, sz, f)
        u = x - (w / 2 if align == "mid" else w if align == "right" else 0)
        if space is not None and w > space + 0.3:
            raise ValueError((t, f, w, space))
        assert u >= -0.1 and u + w < self.W + 0.2, (t, u, w)
        base = y + sz * (0.304)
        self.c.setFillColor(HexColor(col))
        self.c.setFont(f, sz)
        self.c.drawString(u, self.H - base, t)
        font = "Times New Roman, Liberation Serif, serif"
        style = ' font-weight="bold"' if "B" in f else ""
        if "I" in f:
            style += ' font-style="italic"'
        self.s.append(
            f'<text x="{fmt(u)}" y="{fmt(base)}" fill="{col}" font-size="{fmt(sz)}" font-family="{font}"{style}>{attr(t)}</text>'
        )
        self.alltext.append((t, u, base, w, sz, f))
        self.ntext += 1
        return w

    def box(self, x, y, w, h, fill=None, stroke=None, lw=0.6):
        c = self.c
        if fill:
            c.setFillColor(HexColor(fill))
        if stroke:
            c.setLineWidth(lw)
            c.setStrokeColor(HexColor(stroke))
        c.rect(x, self.H - y - h, w, h, stroke=int(bool(stroke)), fill=int(bool(fill)))
        self.s.append(
            f'<rect x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" fill="{fill or "none"}" stroke="{stroke or "none"}" stroke-width="{fmt(lw)}"/>'
        )

    def line(self, pts, col=SLATE, lw=1, dash=None):
        c = self.c
        c.saveState()
        c.setLineJoin(1)
        c.setLineCap(0)
        c.setLineWidth(lw)
        c.setStrokeColor(HexColor(col))
        if dash:
            c.setDash(dash)
        p = c.beginPath()
        p.moveTo(pts[0][0], self.H - pts[0][1])
        for u, v in pts[1:]:
            p.lineTo(u, self.H - v)
        c.drawPath(p, fill=0, stroke=1)
        c.restoreState()
        ds = ' stroke-dasharray="' + " ".join(map(fmt, dash)) + '"' if dash else ""
        self.s.append(
            '<polyline points="'
            + " ".join(fmt(u) + "," + fmt(v) for u, v in pts)
            + f'" fill="none" stroke="{col}" stroke-width="{fmt(lw)}" stroke-linejoin="round"{ds}/>'
        )

    def poly(self, pts, col):
        c = self.c
        c.setFillColor(HexColor(col))
        p = c.beginPath()
        p.moveTo(pts[0][0], self.H - pts[0][1])
        for u, v in pts[1:]:
            p.lineTo(u, self.H - v)
        p.close()
        c.drawPath(p, fill=1, stroke=0)
        self.s.append(
            '<polygon points="'
            + " ".join(fmt(u) + "," + fmt(v) for u, v in pts)
            + f'" fill="{col}"/>'
        )

    def dot(self, x, y, r=2.25, col=TEAL, open_=False):
        c = self.c
        c.setFillColor(HexColor(WHITE if open_ else col))
        c.setLineWidth(0.95)
        c.setStrokeColor(HexColor(col))
        c.circle(x, self.H - y, r, stroke=int(open_), fill=1)
        self.s.append(
            f'<circle cx="{fmt(x)}" cy="{fmt(y)}" r="{fmt(r)}" fill="{WHITE if open_ else col}" stroke="{col if open_ else "none"}" stroke-width="0.95"/>'
        )

    def arrow(self, pts, col=SLATE, lw=1.1, size=5, dash=None):
        x, y = pts[-1]
        u, v = pts[-2]
        d = math.hypot(x - u, y - v)
        dx = (x - u) / d
        dy = (y - v) / d
        assert d > size * 0.93, (pts, size)
        a, b = x - size * dx, y - size * dy
        w = 0.475 * size
        self.line(pts[:-1] + [(a + 0.36 * dx, b + 0.36 * dy)], col, lw, dash)
        self.poly([(x, y), (a + w * dy, b - w * dx), (a - w * dy, b + w * dx)], col)

    def image(self, key, v, x, y, w, edge=True):
        assert v.dtype == np.uint8 and v.ndim in [2, 3]
        h = w * v.shape[0] / v.shape[1]
        dpi = v.shape[1] * 72.0 / w
        assert dpi >= 300 - 1.0e-6, (key, dpi)
        f = io.BytesIO()
        Image.fromarray(v).save(f, format="PNG", compress_level=7)
        f.seek(0)
        self.c.drawImage(ImageReader(f), x, self.H - y - h, w, h)
        b64 = base64.b64encode(f.getvalue()).decode("ascii")
        self.s.append(
            f'<image id="{key}" x="{fmt(x)}" y="{fmt(y)}" width="{fmt(w)}" height="{fmt(h)}" xlink:href="data:image/png;base64,{b64}" preserveAspectRatio="xMidYMid meet"/>'
        )
        self.images.append((key, round(dpi, 3), hashlib.sha256(v.tobytes()).hexdigest()))
        if edge:
            self.box(x, y, w, h, None, "#B7C9CB", 0.39)

    def finish(self):
        self.c.showPage()
        self.c.save()
        self.s.append("</svg>")
        svg = OUT / (self.name + ".svg")
        svg.write_text("\n".join(self.s), encoding="utf-8")
        ET.parse(svg)
        with fitz.open(OUT / (self.name + ".pdf")) as pdf:
            assert len(pdf) == 1
            page = pdf[0]
            for q in page.get_fonts():
                assert len(pdf.extract_font(q[0])[-1]) > 300, q
            for size, tag in [(2, "_preview"), (3, "_large")]:
                page.get_pixmap(matrix=fitz.Matrix(size, size)).save(
                    OUT / (self.name + tag + ".png")
                )
            assert len(page.get_image_info()) == len(self.images)
        print(
            self.name,
            "elements",
            len(self.s),
            "text",
            self.ntext,
            "image count",
            len(self.images),
            "lowest dpi",
            min(q[1] for q in self.images),
        )
        (OUT / (self.name + "_audit.json")).write_text(
            json.dumps(
                dict(images=self.images, labels=self.alltext, groups=self.names),
                indent=1,
                ensure_ascii=False,
            ),
            encoding="utf8",
        )


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def fp(m):
    return hashlib.sha256(m.tobytes()).hexdigest()


def audit():
    with np.load(PLATES / "carrier_maps.npz", allow_pickle=False) as f:
        assert len(f["slots"]) == 12 and int(f["slots"][f["overlaps"].argmax()]) == 371
        a, b = f["known"]
        y = f["base"]
        z = f["responses"]
        assert [int(f[t]) for t in ["n_crack", "outside", "agreed", "other"]] == [606, 578, 156, 17]
        assert not (a[131, 185] or b[131, 185]) and (z[:, 131, 185] > 8).all()
    counts = [int(v.sum()) for v in [~a & ~b, a & ~b, ~a & b, a & b]]
    assert counts == [62901, 1786, 664, 185]
    mid = 41
    k = mid - 1
    meta = read(PLATES / "masonry.json")[str(mid)]
    folder = UK
    for file in ("masonry_crack_images.zip", "masonry_crack_masks.zip"):
        if not (folder / file).is_file():
            raise FileNotFoundError("Set CP_MASONRY to the directory containing " + file)

    def pull(part, kind):
        with ZipFile(folder / ("masonry_crack_" + part + ".zip")) as f:
            return f.read(meta["source"][kind])

    photo = Image.open(io.BytesIO(pull("images", "file"))).convert("RGB")
    assert hashlib.sha256(str(photo.size).encode() + photo.tobytes()).hexdigest() == meta["digest"]
    lab = pull("masks", "mask")
    assert hashlib.sha256(lab).hexdigest() == meta["annotation"]
    gt = np.asarray(Image.open(io.BytesIO(lab)).convert("L")) == 255
    assert gt.shape == (3000, 4000) and gt.sum() == 100698
    log = read(PLATES / "scores/0_0_union.json")
    assert (
        log["model"]["source"] == "cracktree260"
        and log["model"]["scope"] == "common"
        and log["model"]["seed"] == 0
    )
    assert (
        log["model"]["arm"] == "union"
        and log["model"]["cut"] == log["operating"]["threshold"] == 0.15
    )
    assert digest(PLATES / "scores/0_0_union.npz") == log["rows_sha256"]
    with np.load(PLATES / "cases/0_0_union.npz", allow_pickle=False) as r:
        assert r["hash"].item() == log["model"]["logits"]
        raw = r["logits"][r["indices"].tolist().index(k)]
    assert raw.shape == (256, 256)
    cut = log["cuts"]["0.01"]["logit"]
    assert (raw != cut).all()
    p = expit(raw)
    pred1 = p >= 0.15
    pred2 = raw > cut
    own = lambda n: np.minimum(255, (2 * np.arange(n) + 1) * 256 // (2 * n))
    result = {}
    with np.load(PLATES / "scores/0_0_union.npz", allow_pickle=False) as r:
        assert int(r["src_cells"][k]) == pred1.sum()
        assert r["pos"][k] == gt.sum()
        for kind, which in [("src", pred1), ("whole", pred2)]:
            mask = which[np.ix_(own(3000), own(4000))]
            got = list(map(int, [(mask & gt).sum(), (mask & ~gt).sum()]))
            assert got == [r[kind + "_tp"][k], r[kind + "_fp"][k]]
            result[kind] = dict(hits=got[0], false=got[1], grid_positives=int(which.sum()))
        assert r["tie_tp"][k] == r["tie_fp"][k] == 0
        assert (pred2 <= pred1).all()
        assert np.isclose(r["src_fp"].sum() / r["neg"].sum(), log["operating"]["fpr"])
    result["source_cutoff"] = 0.15
    result["all_masonry_fpr"] = log["operating"]["fpr"]
    result["field_cutoff_logit"] = cut
    result["CFD_094"] = counts
    result["cell_inputs"] = {
        k: fp(m)
        for k, m in [("base", y), ("scores", z), ("cores", np.stack([a, b])), ("masonry", raw)]
    }
    print(result["src"], result["whole"], result["all_masonry_fpr"])
    (OUT / "Fig2.json").write_text(json.dumps(result, indent=1))
    return (a, b), expit(y), expit(z), np.array(photo), p, pred1, pred2, gt


BLACK = "#222D33"
SOFT = "#40545C"
LINE = "#BDC4C1"
SEA = "#007A70"
FIRE = "#AE3D23"
WARM = "#FFBB67"
MINT = "#52DECD"
COLD = "#18282F"


def line(d, x1, y1, x2, y2, c=LINE, w=0.54):
    d.line([(x1, y1), (x2, y2)], c, w)


def arr(d, *points, c=BLACK, w=0.81, cap=4.7):
    d.arrow(list(points), c, w, cap)


def h(d, x1, x2, y, c=BLACK, cap=4.7):
    arr(d, (x1, y), (x2, y), c=c, cap=cap)


def label(d, x, y, t, z=10.9, b=False, c=BLACK, align="mid", limit=None):
    f = "TB" if b else "T"
    return d.text(x, y, t, z, f, c, align, limit)


def heading(d, k, x, y, en):
    d.text(x, y, "(" + k + ")", 12.45, "TB", BLACK, "left")
    label(d, x + 19, y, en, 12.45, True, BLACK, "left")


def val(d, x, y, t, z=12.7, c=BLACK):
    d.text(x, y, t, z, "TI", c)


def stack(d, x, y, w, small=False):
    # Actual resolutions: 128 64 32 16 8, then 16 32 64 128 256 and one output.
    gap = w / 10.35
    s = gap / 12.8
    xs = [x + (j + 0.42) * gap for j in range(10)] + [x + 10.22 * gap]
    levels = [1, 2, 3, 4, 5, 4, 3, 2, 1, 0, 0]
    H = (
        [16, 14, 12, 11, 10, 11, 12, 14, 16, 18, 18]
        if small
        else [26, 23, 20, 17, 14, 17, 20, 23, 26, 29, 29]
    )
    Y = [y + u * (5.1 if small else 9.0) for u in levels]
    W = [k * s for k in [5.1, 5.1, 5.8, 6.9, 8.2, 6.9, 5.8, 5.1, 4.6, 4.6, 2.5]]
    for k in range(4):
        y1 = Y[k] + H[k] * 0.23
        if small:
            line(d, xs[k] + W[k] * 0.5, y1, xs[8 - k] - W[8 - k] * 0.5, y1, "#8DA39F", 0.56)
        else:
            arr(
                d,
                (xs[k] + W[k] * 0.5 + 0.9, y1),
                (xs[8 - k] - W[8 - k] * 0.5 - 1, y1),
                c="#839C99",
                w=0.61,
                cap=3.35,
            )
    for j in range(10):
        x1 = xs[j] + W[j] / 2
        x2 = xs[j + 1] - W[j + 1] / 2
        y1 = Y[j] + H[j] * 0.70
        y2 = Y[j + 1] + H[j + 1] * 0.70
        if small:
            line(d, x1, y1, x2, y2, BLACK, 0.77)
        else:
            arr(d, (x1 + 0.2, y1), (x2 - 0.3, y2), cap=3.3, w=0.8)
    for i, (u, v, w0, h0) in enumerate(zip(xs, Y, W, H)):
        col = "#25343B" if i < 5 or i == 10 else "#35665F"
        d.box(u - w0 * 0.5, v, w0, h0, col)
        if not small and i < 10:
            # Internal lines distinguish feature blocks from correspondence links.
            for k in np.linspace(v, v + h0, [10, 9, 8, 7, 6, 7, 8, 9, 10, 11][i])[1:-1]:
                line(d, u - w0 * 0.5, k, u + w0 * 0.5, k, WHITE, 0.43)


def schematic(d, x, y, w, h0, view=None, source=False, mask=False):
    d.box(x, y, w, h0, COLD if mask else "#F5F5F1", "#A1ADA8", 0.54)

    def poly(pts, c=BLACK, stroke=0.9):
        d.line([(x + a * w, y + b * h0) for a, b in pts], c, stroke)

    if source:
        poly(
            [
                (0, 0.72),
                (0.10, 0.65),
                (0.16, 0.67),
                (0.31, 0.48),
                (0.45, 0.53),
                (0.61, 0.36),
                (0.72, 0.38),
                (0.81, 0.3),
                (1, 0.23),
            ],
            WHITE if mask else BLACK,
            1.07,
        )
        poly(
            [(0.31, 0.48), (0.28, 0.35), (0.32, 0.28), (0.25, 0.14)], WHITE if mask else BLACK, 0.86
        )
    else:
        poly(
            [
                (0, 0.48),
                (0.09, 0.43),
                (0.19, 0.52),
                (0.25, 0.49),
                (0.34, 0.55),
                (0.40, 0.50),
                (0.49, 0.55),
                (0.56, 0.43),
                (0.64, 0.41),
                (0.70, 0.48),
                (0.8, 0.55),
                (0.87, 0.52),
                (0.91, 0.56),
                (1, 0.5),
            ],
            BLACK,
            1.04,
        )
    if view == "A":
        poly(
            [
                (0.32, 0.08),
                (0.30, 0.2),
                (0.43, 0.41),
                (0.41, 0.47),
                (0.57, 0.73),
                (0.54, 0.76),
                (0.66, 0.96),
            ],
            SEA,
            1.5,
        )
        poly([(0.43, 0.41), (0.57, 0.46), (0.61, 0.55), (0.66, 0.53), (0.74, 0.69)], SEA, 1.21)
        poly([(0.41, 0.47), (0.34, 0.64), (0.30, 0.63), (0.23, 0.75)], SEA, 1.13)
    if view == "B":
        poly(
            [
                (0.18, 0.93),
                (0.25, 0.79),
                (0.26, 0.71),
                (0.4, 0.57),
                (0.49, 0.54),
                (0.59, 0.37),
                (0.57, 0.33),
                (0.66, 0.17),
                (0.68, 0.05),
            ],
            FIRE,
            1.5,
        )
        poly([(0.40, 0.57), (0.29, 0.46), (0.25, 0.31), (0.21, 0.28)], FIRE, 1.18)


def training(d):
    with d.group("Training_flow"):
        heading(d, "a", 3, 9, "Paired training")
        label(d, 500, 9, "8 labeled images and 8 pairs per update", 10.6, False, SOFT, "right")
        label(d, 40, 50, "Labeled", 10.9, True)
        label(d, 40, 63, "source", 10.9, True)
        h(d, 74, 106, 56)
        schematic(d, 109, 39, 46, 34, source=True)
        d.line([(156, 56), (179, 56), (179, 147)], BLACK, 0.8)
        label(d, 40, 91, "One scene", 10.7, True)
        schematic(d, 8, 100, 64, 45)
        line(d, 72.5, 122.5, 87, 122.5, BLACK, 0.78)
        d.dot(87, 122.5, 1.38, BLACK)
        for k, (v, c) in enumerate([("A", SEA), ("B", FIRE)]):
            y = 101 + k * 46
            arr(d, (87, 122.5), (87, y), (106, y))
            schematic(d, 109, y - 17, 46, 34, v)
            d.text(103, y - 10, v, 11.8, "TBI", c)
            line(d, 155.6, y, 179, y, BLACK, 0.8)
        d.dot(179, 89, 1.35, BLACK)
        h(d, 179, 200, 89)
        label(d, 272, 34, "120 epochs on source data", 10.4, False, SOFT)
        label(d, 272, 50, "Shared U-Net", 11.7, True)
        stack(d, 199, 62, 141)
        label(d, 232, 135, "ResNet-18", 10.35, True, BLACK)
        label(d, 311, 135, "Decoder", 10.9, True, "#285A51")
        h(d, 342, 359, 80)
        line(d, 360, 66, 360, 147, BLACK, 0.83)
        d.dot(360, 80, 1.35, BLACK)
        schematic(d, 377, 25, 39, 24, source=True, mask=True)
        label(d, 423, 37, "Source label", 10.4, True, BLACK, "left")
        arr(d, (396.5, 49.5), (396.5, 56.7), cap=3.8)
        h(d, 360, 385, 66)
        val(d, 396.5, 66, "S", 15)
        line(d, 406, 66, 477, 66, BLACK, 0.84)
        arr(d, (477, 66), (477, 88))
        for y, t, col in [(101, "p", SEA), (147, "q", FIRE)]:
            h(d, 360, 379, y)
            val(d, 387, y - 1, t, 14.5, col)
            d.line([(395, y), (404, y), (404, 124)], BLACK, 0.81)
        h(d, 404, 413.5, 124)
        d.text(450, 100, "A, B", 11.5, "TI", BLACK)
        arr(d, (450, 108), (450, 115.5), cap=3.4)
        d.text(428, 123, "0.20", 12.3, "T", BLACK)
        val(d, 447, 123, "L", 14.25)
        d.text(452, 127, "pair", 10, "T", BLACK, "left")
        line(d, 471, 124, 477, 124, BLACK, 0.8)
        arr(d, (477, 124), (477, 105))
        d.dot(477, 96.5, 7.1, BLACK, True)
        d.text(477, 96, "+", 13.8, "T", BLACK)
        d.line([(485, 96.5), (496, 96.5), (496, 169), (421, 169)], BLACK, 0.81)
        label(d, 381, 169, "100 updates", 11, False, BLACK)
        arr(d, (343, 169), (271, 169), (271, 146))
        line(d, 2, 186, 502, 186)


def example(d, data):
    (a, b), base, z = data[:3]
    with d.group("Training_example"):
        heading(d, "b", 3, 201, "The same existing crack in both views")
        label(d, 500, 201, "CFD 094, before updating", 10.8, False, SOFT, "right")

        # Display derived numerical fields as cell grids with exact uniform sites.
        def grid(v):
            return np.repeat(np.repeat(v[36:236, 28:228], 2, 0), 2, 1)

        def sw(z):
            return np.rint(
                rgba(COLD) + (rgba("#FCFFFC").astype(float) - rgba(COLD)) * z[..., None]
            ).astype("uint8")

        am = sw(base)
        am[a] = rgba(MINT)
        am[b] = rgba(WARM)
        am[a & b] = rgba("#ED8092")
        for j, (x, en, v) in enumerate(
            [
                (4, "Inserted cores", am),
                (111, "Score after A", sw(z[0])),
                (218, "Score after B", sw(z[1])),
            ]
        ):
            ss = 94
            yy = 233
            label(d, x + ss / 2, 221, en, 10.95, True)
            d.image(["core_overlay", "score_A", "score_B"][j], grid(v), x, yy, ss, False)
            u = x + (185 + 0.5 - 28) * ss / 200
            v1 = yy + (131 + 0.5 - 36) * ss / 200
            arr(d, (u + 7.5, v1 - 16), (u + 1.1, v1 - 2.5), c=WHITE, w=0.95, cap=4.4)
        line(d, 324, 215, 324, 327)
        label(d, 338, 221, "Core", 10.7, True, BLACK, "left")
        label(d, 451, 221, "Labels in A, B", 10.7, True)
        line(d, 335, 232, 500, 232)
        for i, (en, clr, items) in enumerate(
            [
                ("Neither", COLD, [(0, 0), (1, 1)]),
                ("A only", MINT, [(1, 0), (1, 1)]),
                ("B only", WARM, [(0, 1), (1, 1)]),
                ("Both", "#ED8092", [(1, 1)]),
            ]
        ):
            y = 244 + i * 18.5
            d.box(338, y - 3.2, 6.4, 6.4, clr)
            label(d, 350, y, en, 10.3, False, BLACK, "left")
            for j, v in enumerate(items):
                x = 451 if len(items) == 1 else (428, 474)[j]
                for dx, y0 in zip([-6, 6], v):
                    d.dot(x + dx, y, 3.34, BLACK, not y0)
            if len(items) == 2:
                label(d, 451, y - 0.3, "or", 10.3, False, SOFT)
        line(d, 335, 310, 500, 310)
        for x, u, v in [(341, "Crack", 0), (415, "Background", 1)]:
            d.dot(x, 321, 3.25, BLACK, v)
            label(d, x + 9, 321, u, 10.4, False, SOFT, "left")
        line(d, 2, 340, 502, 340)


def inference(d, data):
    rgb, pr, src, perf, gt = data[3:]
    # Restore each grid site to the same native pixel centers used to score the two cutoffs.
    own = lambda n: np.minimum(255, (2 * np.arange(n) + 1) * 256 // (2 * n))
    selector = np.ix_(own(3000), own(4000))

    def showmask(v):
        m = v[selector]
        a = np.empty((3000, 4000, 3), np.uint8)
        a[:] = rgba(COLD)
        a[m & gt] = rgba("#5AF5BC")
        a[m & ~gt] = rgba("#FF982F")
        return a

    with d.group("Single_image_inference"):
        heading(d, "c", 3, 356, "Single-image inference")
        label(d, 52, 381, "Masonry 041", 10.9, True)
        d.image(
            "Masonry_041",
            np.asarray(Image.fromarray(rgb).resize((1024, 768), Image.Resampling.LANCZOS)),
            4,
            395,
            96,
        )
        h(d, 102, 116, 431)
        label(d, 149, 381, "Fixed U-Net", 10.8, True)
        stack(d, 117, 413, 65, True)
        label(d, 149, 480, "Filtered input", 10.3, False, SOFT)
        h(d, 184, 196, 431)
        label(d, 246, 381, "Crack score", 10.9, True)
        c = (
            (
                rgba(COLD).astype(float)
                + (rgba("#F6FDFA").astype(float) - rgba(COLD).astype(float)) * pr[..., None]
            )
            .round()
            .astype("uint8")
        )
        d.image("output_score", c[selector], 198, 395, 96, False)
    with d.group("Two_cutoffs_on_the_same_ranking"):
        line(d, 300, 352, 300, 488)
        heading(d, "d", 307, 356, "Two cutoffs, one score map")
        for x, u, v, key in [
            (306, "Source cutoff 0.15", src, "source_mask"),
            (406, "1% survey FPR", perf, "comparison_mask"),
        ]:
            label(d, x + 48, 381, u, 10.75, True)
            d.image(key, showmask(v), x, 395, 96, False)
        for x, color, en in [(324, "#5AF5BC", "Crack hit"), (409, "#FF982F", "False alarm")]:
            d.box(x, 476.5, 7, 7, color, SOFT, 0.35)
            label(d, x + 12, 480, en, 10.45, False, BLACK, "left")


def shading(d):
    with d.group("Probability_scale"):
        x = 222
        y = 477.5
        for j in range(64):
            v = (
                (rgba(COLD) + (rgba("#F6FDFA").astype(float) - rgba(COLD)) * j / 63)
                .round()
                .astype("uint8")
            )
            d.box(x + j * 0.75, y, 1.04 if j != 63 else 0.75, 5, "#" + v.tobytes().hex())
        d.box(x, y, 48, 5, None, SOFT, 0.38)
        d.text(x - 7, 480, "0", 10, "T", SOFT)
        d.text(x + 55, 480, "1", 10, "T", SOFT)


def draw():
    data = audit()
    title = "Paired training and single-image inference"
    note = "(a) Training diagram. (b) Generated cores and scores only, case CFD 094, source CrackLS315 seed 0. (c,d) Masonry 041, source CrackTree260, seed 0. Native-pixel masks mark true and false positives at the fixed source cutoff and at 1% FPR over the survey. K. A. Storey and A. L. Snowball (2026), Annotated image dataset of masonry building cracks. https://doi.org/10.5281/zenodo.18458458. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Photograph shown at reduced scale. Outputs compared to the provider annotations."
    d = Sheet("Fig2", 504, 491, title, note)
    training(d)
    example(d, data)
    inference(d, data)
    shading(d)
    d.finish()
