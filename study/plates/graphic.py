"""Dimensions are typographic points, y increasing down the page."""

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pymupdf as fitz
from PIL import Image, ImageColor
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas

DRAWDIR = Path(__file__).resolve().parent
PUB = DRAWDIR.parent
L = DRAWDIR / "data"
B = Path(os.environ.get("CP_DIAGNOSTICS", str(Path.cwd()/"diagnostics"))).expanduser().resolve()
S = PUB/"records"
RAW = Path(os.environ.get("CP_ORIGINALS", str(Path.cwd()/"provider-files"))).expanduser().resolve()
UK = Path(os.environ.get("CP_MASONRY", str(RAW))).expanduser().resolve()
TUNNEL = Path(os.environ.get("CP_CTCD", str(RAW))).expanduser().resolve()
A = Path(os.environ.get("CP_OUT", str(Path.cwd()/"current-figures"))).expanduser().resolve()
A.mkdir(exist_ok=True, parents=True)
sys.path.insert(0,str(PUB/"carrier_tests"))
from offline_tools import setup, verify
setup(DRAWDIR)

INK = "#222D33"
MID = "#40545C"
LIGHT = "#77878D"
NAVY = "#45647A"
TEAL = "#1B7885"
CYAN = "#177C90"
HOT = "#B65347"
GOLD = "#E8A537"
GOLDD = "#915608"
MINT = "#198271"
PLUM = "#705478"
PALE = "#E5F2F1"
BLUE = "#EBF1F4"
RUST = "#F8EBE8"
LAV = "#F1EDF6"
GREY = "#F4F6F6"
RULE = "#B7C3C6"
MAJOR = "#86989D"
SOFT = "#DAE2E4"
DARK = "#15262E"
WHITE = "#FFFFFF"
CROP = "#FFD048"
REAL = "#126E7B"
MIXED = "#C67C1A"
RICHTP = "#009774"
RICHFN = "#2273BD"
RICHFP = "#D66C14"
D = ["cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack"]
names = ["CrackTree260", "CRACK500", "CrackLS315", "CFD", "S2DS"]
tnames = dict(zip(D, names))
targets = ["CT260", "C500", "LS315", "CFD", "S2DS"]
tshort = dict(zip(D, targets))
uv = ("H", "v6_unlinked", "v6")


def register_typefaces():
    if os.environ.get("CP_LIBERATION"):
        folder = Path(os.environ["CP_LIBERATION"]).expanduser()
        sets = [
            [
                "Liberation" + f + "-" + x + ".ttf"
                for x in ("Regular", "Bold", "Italic", "BoldItalic")
            ]
            for f in ("Serif", "Sans")
        ]
    else:
        folder = Path(os.environ.get("CP_FONTS", "C:/Windows/Fonts")).expanduser()
        sets = [
            ["times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf"],
            ["arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf"],
        ]
    if not all((folder / f).is_file() for files in sets for f in files):
        raise FileNotFoundError(
            "Set CP_FONTS or CP_LIBERATION to the directory containing the eight font files listed in the guide."
        )
    for codes, files in zip(("ABIJ", "UVXY"), sets, strict=True):
        for code, name in zip(codes, files, strict=True):
            fonts.registerFont(TTFont(code, str(folder / name)))


register_typefaces()


def read(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def rows(f):
    with open(f, encoding="utf-8-sig", newline="") as g:
        return list(csv.DictReader(g))


def col(c):
    return HexColor(c)


def pixels(c):
    return np.array(ImageColor.getrgb(c), dtype="uint8")


def sign(x, d=2):
    s = f"{x:+.{d}f}"
    return s.replace("-", "−")


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "−")


def width(s, size=8.5, b=False):
    return fonts.stringWidth(str(s), "B" if b else "A", size)


def shade(a, f, base=WHITE):
    return "#{:02x}{:02x}{:02x}".format(
        *tuple(np.rint(pixels(a) * f + pixels(base) * (1 - f)).astype("uint8"))
    )


class Plate:
    def __init__(self, n, h, title, w=504, photo=False):
        self.w = w
        self.h = h
        self.n = n
        self.o = A / f"Fig{n}.pdf"
        self.title = title
        self.photo = photo
        self.c = canvas.Canvas(
            str(self.o),
            pagesize=(w, h),
            pageCompression=1,
            invariant=True,
            initialFontName="A",
            initialFontSize=8.5,
        )
        self.c.setTitle(title)
        self.c.setAuthor("Y. Bao et al.")
        self.c.setCreator("CF-CrackSynth")
        self.words = []
        self.images = []
        self.links = []
        self.c.setLineJoin(1)

    def text(
        self,
        x,
        y,
        s,
        size=8.6,
        color=INK,
        b=False,
        align="left",
        limit=None,
        italic=False,
        turn=0,
        sans=False,
    ):
        s = str(s)
        c = self.c
        f = ("J" if b else "I") if italic else ("B" if b else "A")
        if sans:
            f = dict(zip("ABIJ", "UVXY"))[f]
        L = fonts.stringWidth(s, f, size)
        if limit is not None:
            assert L <= limit + 0.15, (s, L, limit)
        assert size >= 9.09, (s, size)
        shift = {"left": 0, "center": L / 2, "right": L}[align]
        if not turn:
            assert (
                x - shift >= -0.1
                and x - shift + L <= self.w + 0.1
                and y - size / 2 >= -0.5
                and y + size * 0.6 <= self.h + 0.5
            ), (s, x, y, L)
        self.words.append((s, x - shift, y, L, size, turn))
        c.saveState()
        c.translate(x, self.h - y)
        if turn:
            c.rotate(turn)
        c.setFillColor(col(color))
        c.setFont(f, size)
        c.drawString(-shift, -(0.345 if sans else 0.32) * size, s)
        c.restoreState()
        return L

    def center(self, x, y, s, size=8.6, color=INK, b=False, limit=None, **kw):
        return self.text(x, y, s, size, color, b, "center", limit, **kw)

    def right(self, x, y, s, size=8.6, color=INK, b=False, limit=None, **kw):
        return self.text(x, y, s, size, color, b, "right", limit, **kw)

    def line(self, x, y, u, v, color=RULE, lw=0.6, dash=None):
        c = self.c
        c.saveState()
        c.setStrokeColor(col(color))
        c.setLineWidth(lw)
        if dash:
            c.setDash(dash)
        c.line(x, self.h - y, u, self.h - v)
        c.restoreState()

    def poly(self, points, fill=None, color=None, lw=0.6, close=True):
        c = self.c
        c.saveState()
        p = c.beginPath()
        p.moveTo(points[0][0], self.h - points[0][1])
        for x, y in points[1:]:
            p.lineTo(x, self.h - y)
        if close:
            p.close()
        if fill:
            c.setFillColor(col(fill))
        if color:
            c.setStrokeColor(col(color))
            c.setLineWidth(lw)
        c.drawPath(p, fill=int(fill is not None), stroke=int(color is not None))
        c.restoreState()

    def rect(self, x, y, w, h, fill=None, edge=None, lw=0.55):
        c = self.c
        c.saveState()
        if fill:
            c.setFillColor(col(fill))
        if edge:
            c.setStrokeColor(col(edge))
            c.setLineWidth(lw)
        c.rect(
            x,
            self.h - y - h,
            w,
            h,
            fill=int(fill is not None),
            stroke=int(edge is not None),
        )
        c.restoreState()

    def circle(self, x, y, r, fill, color=None, lw=0.55):
        c = self.c
        c.saveState()
        if fill:
            c.setFillColor(col(fill))
        if color:
            c.setStrokeColor(col(color))
            c.setLineWidth(lw)
        c.circle(
            x, self.h - y, r, fill=int(fill is not None), stroke=int(color is not None)
        )
        c.restoreState()

    def mark(self, x, y, r, fill, shape="o", edge=None, lw=0.55):
        if shape == "s":
            self.rect(x - r, y - r, 2 * r, 2 * r, fill, edge, lw)
        elif shape == "d":
            self.poly(
                [
                    (x - r * 1.25, y),
                    (x, y - r * 1.25),
                    (x + r * 1.25, y),
                    (x, y + r * 1.25),
                ],
                fill,
                edge,
                lw,
            )
        elif shape == "^":
            self.poly(
                [
                    (x - r * 1.2, y + r * 0.86),
                    (x, y - r * 1.3),
                    (x + r * 1.2, y + r * 0.86),
                ],
                fill,
                edge,
                lw,
            )
        elif shape == "x":
            self.line(x - r, y - r, x + r, y + r, fill, lw)
            self.line(x - r, y + r, x + r, y - r, fill, lw)
        else:
            self.circle(x, y, r, fill, edge, lw)

    def arrow(self, x, y, u, v, color=MID, lw=0.9, size=3.6):
        d = math.hypot(v - y, u - x)
        e = (u - x) / d
        f = (v - y) / d
        a = u - e * size
        b = v - f * size
        self.line(x, y, a, b, color, lw)
        self.poly(
            [
                (u, v),
                (a - 0.57 * f * size, b + 0.57 * e * size),
                (a + 0.57 * f * size, b - 0.57 * e * size),
            ],
            color,
        )

    def panel(self, y, letter, title, x=2, w=None, sz=11.75, align="center"):
        w = w or self.w - 2 * x
        self.text(x, y, "(" + letter + ")", 12.25, INK, True)
        if align == "center":
            self.center(x + w / 2 + 4, y, title, sz, INK, True, w - 31)
        else:
            self.text(x + 20, y, title, sz, INK, True, limit=w - 21)

    def route(self, pts, c=MID, lw=1.0, ar=4.6):
        for z in range(len(pts) - 2):
            self.line(*pts[z], *pts[z + 1], c, lw)
        self.arrow(*pts[-2], *pts[-1], c, lw, ar)

    def border(self, x, y, w, h, color=MID, r=5, lw=0.84, dash=None, fill=None):
        c = self.c
        c.saveState()
        c.setStrokeColor(col(color))
        c.setLineWidth(lw)
        if dash:
            c.setDash(dash)
        if fill:
            c.setFillColor(col(fill))
        c.roundRect(x, self.h - y - h, w, h, r, stroke=1, fill=int(bool(fill)))
        c.restoreState()

    def high(self, x, y, w, h, color=CROP):
        self.rect(x, y, w, h, None, DARK, 2.1)
        self.rect(x, y, w, h, None, color, 1.12)

    def swatch(self, x, y, color, txt, sz=9.7, outline=None):
        self.rect(x, y - 3.65, 9.3, 7.3, color, outline, 0.51)
        self.text(x + 14, y, txt, sz, INK)

    def key(self, x, y, shape, c, lab, sz=9.7):
        self.mark(x, y, 3.3, c, shape)
        self.text(x + 9, y, lab, sz, INK)

    def colorbar(self, x, y, width, height, vertical=False):
        c = self.c
        c.saveState()
        path = c.beginPath()
        origin = self.h - y - height
        path.rect(x, origin, width, height)
        c.clipPath(path, stroke=0, fill=0)
        # Opaque vector slices follow the exact RGB ramp used by the maps.
        # Overlap the next edge slightly to avoid rasterizer hairlines.
        n = 256
        delta = (height if vertical else width) / n
        for j in range(n):
            c.setFillColor(col(palette(j / (n - 1))))
            if vertical:
                c.rect(x, origin + j * delta, width, delta + 0.4, fill=1, stroke=0)
            else:
                c.rect(x + j * delta, origin, delta + 0.4, height, fill=1, stroke=0)
        c.restoreState()

    def gridmap(self, a, x, y, L, edge=None):
        k = math.ceil(305 * L / (72 * min(a.shape[:2])))
        ar = np.repeat(np.repeat(a, k, 0), k, 1) if k > 1 else a
        return self.img(ar, x, y, L, sample="map", frame=edge)

    def img(
        self, a, x, y, w, h=None, fit=True, frame=None, dpi_limit=850, sample="rgb"
    ):
        if not isinstance(a, Image.Image):
            a = Image.fromarray(a)
        aw, ah = a.size
        h = h if h else ah / aw * w
        if fit:
            k = min(w / aw, h / ah)
            x += (w - aw * k) / 2
            y += (h - ah * k) / 2
            w = aw * k
            h = ah * k
        if min(aw / w, ah / h) * 72 > dpi_limit + 30 and sample == "rgb":
            a = a.resize(
                (round(w * dpi_limit / 72), round(h * dpi_limit / 72)),
                Image.Resampling.LANCZOS,
            )
        if a.mode != "RGB":
            a = a.convert("RGB")
        dpi = min(a.width / w, a.height / h) * 72
        assert dpi > 299, (dpi, x, y, w, h, aw, ah)
        self.images.append(
            {
                "x": x,
                "y": y,
                "w": w,
                "h": h,
                "source": [aw, ah],
                "embedded": a.size,
                "dpi": round(dpi, 1),
            }
        )
        self.c.drawImage(ImageReader(a), x, self.h - y - h, w, h, mask=None)
        if frame:
            self.rect(x, y, w, h, None, frame, 0.48)
        return x, y, w, h

    def finish(self):
        self.c.showPage()
        self.c.save()
        doc = fitz.open(self.o)
        assert len(doc) == 1
        if self.photo is True:
            # Display the source and licensing alongside the data in PDF metadata.
            rights = "IBM Research. Cracks in the Foundation (CiF). CDLA-Permissive-2.0. https://cdla.dev/permissive-2-0/"
            doc.set_metadata(
                dict(
                    doc.metadata,
                    subject=rights,
                    keywords="CiF, CDLA-Permissive-2.0, https://cdla.dev/permissive-2-0/",
                )
            )
            from xml.sax.saxutils import escape

            rights = (
                rights
                + "\n\n"
                + (PUB / "licenses/CDLA-Permissive-2.0.txt").read_text(encoding="utf-8-sig")
            )
            doc.set_xml_metadata(
                """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/" xmlns:dc="http://purl.org/dc/elements/1.1/" xmpRights:WebStatement="https://cdla.dev/permissive-2-0/"><dc:rights><rdf:Alt><rdf:li xml:lang="x-default">"""
                + escape(rights)
                + """</rdf:li></rdf:Alt></dc:rights></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>"""
            )

            buf = doc.tobytes(garbage=3, deflate=True)
            doc.close()
            self.o.write_bytes(buf)
            doc = fitz.open(self.o)
        elif self.photo:
            # Capture author, dataset, persistent identifier, license and processing in the standalone file.
            doc.set_metadata(dict(doc.metadata, subject=self.photo, keywords="cracks, damage localization, generated prediction maps"))
            buf=doc.tobytes(garbage=3,deflate=True)
            doc.close()
            self.o.write_bytes(buf)
            doc=fitz.open(self.o)
        pg = doc[0]
        print(
            self.o.name,
            self.w,
            self.h,
            len(self.words),
            "raster",
            len(self.images),
            "lowest dpi",
            min((t["dpi"] for t in self.images), default=None),
            round(self.o.stat().st_size / 1e6, 2),
            "MB",
        )
        for x in pg.get_fonts():
            if not doc.extract_font(x[0])[3]:
                raise ValueError(("unembedded", x))
        for label, d in [("review", 148)] if os.environ.get("CP_PREVIEW") else []:
            pm = pg.get_pixmap(dpi=d, alpha=False)
            pm.save(str(A / (self.o.stem + "_" + label + ".png")))
        doc.close()
        log = {
            "title": self.title,
            "words": self.words,
            "images": self.images,
            "dims": [self.w, self.h],
        }
        (A / (self.o.stem + ".json")).write_text(
            json.dumps(log, ensure_ascii=False, indent=1), encoding="utf8"
        )


def linear(x0, x1, lo, hi):
    def func(x):
        return x0 + (x - lo) / (hi - lo) * (x1 - x0)

    return func


def axis(p, x0, x1, y0, y1, ticks, place="bottom", digits=1, fmt=None, line=True):
    loc = linear(x0, x1, ticks[0], ticks[-1])
    for v in ticks:
        x = loc(v)
        if line:
            p.line(
                x,
                y0,
                x,
                y1,
                MID if v == 0 else SOFT,
                0.66 if v == 0 else 0.43,
                [2.6, 2.5] if v == 0 else None,
            )
        y = y0 - 10 if place == "top" else y1 + 10
        label = fmt(v) if fmt else ("0" if not v else num(v, digits))
        p.center(x, y, label, 9.25, MID)
    return loc


def ci(
    p,
    scale,
    y,
    r,
    color=TEAL,
    shape="o",
    r0=2.0,
    sw=0.85,
    cap=1.9,
    key="estimate",
    suff="95",
    d=100,
    edge=WHITE,
):
    v, l, h = [d * float(r[k]) for k in (key, "lo" + suff, "hi" + suff)]
    x = scale(v)
    xl = scale(l)
    xh = scale(h)
    p.line(xl, y, xh, y, color, sw)
    for f in [xl, xh]:
        p.line(f, y - cap, f, y + cap, color, sw * 0.78)
    p.mark(x, y, r0, color, shape, edge, 0.4)
    return v


def gridcolor(mask, c1, c0):
    ar = np.empty(mask.shape + (3,), np.uint8)
    ar[:] = pixels(c0)
    ar[mask] = pixels(c1)
    return ar


def choose(r, **kw):
    [d] = [a for a in r if all(a[k] == v for k, v in kw.items())]
    return d


def palette(z):
    rgb1 = pixels("#F6FAF8")
    rgb2 = pixels("#126776")
    return "#{:02x}{:02x}{:02x}".format(
        *tuple(np.rint(rgb1 * (1 - z) + rgb2 * z).astype("uint8"))
    )

def archived_mask(uid):
    from scipy.io import loadmat
    import hashlib
    row=choose(rows(S / "catalog/CPENG9187-INDEX.csv"),uid=uid)
    path=RAW/Path(row['source_label']).name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==row["raw_mask_sha"]
    if path.suffix.lower()=='.mat':
        mask=loadmat(path,simplify_cells=True)['groundTruth']['Segmentation']==2
    else:
        with Image.open(path)as im:mask=np.array(im.convert("L"))>0
    grid=Image.fromarray(mask.astype("u1")).resize((int(row["w"]),int(row["h"])),Image.Resampling.NEAREST)
    assert hashlib.sha256((np.array(grid)>0).tobytes()).hexdigest()==row["binary"]
    return np.array(grid.resize((256,256),Image.Resampling.NEAREST))>0

def recorded(panel,key):
    from zipfile import ZipFile
    import hashlib
    folder=PUB/"audit_decisions"
    path=panel+"/"+key+"/result.json"
    with ZipFile(folder/"ledger.zip") as z:
        raw=z.read("sealed/"+path)
    assert hashlib.sha256(raw).hexdigest()==read(folder/"receipts.json")[path]
    return json.loads(raw)

def load_tunnel(m):
    import hashlib
    q=choose(rows(PUB/"audit_protocol/audit_roster.csv"),collection="tunnel",uid=m["id"])
    maps=dict(np.load(L/"locations.npz",allow_pickle=False))
    for k in ("image","mask"):
        h=q[k+"_id"]
        names=[TUNNEL/q[k],TUNNEL/(h+".bmp"),TUNNEL/Path(q[k]).relative_to("Complex Tunnel Crack Dataset (CTCD)")]
        p=next((f for f in names if f.is_file()),None)
        if p is None:raise FileNotFoundError(str(TUNNEL/q[k]))
        assert hashlib.sha256(p.read_bytes()).hexdigest()==h
        with Image.open(p)as im:
            if k=="image":maps["rgb"]=np.array(im.convert("RGB"))
            else:
                mask=np.array(im.convert("L"))
                assert set(np.unique(mask))=={0,255}
                maps["positive"]=mask==255
    return maps
