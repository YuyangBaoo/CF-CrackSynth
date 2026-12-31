"""Run one survey from a photograph and a CSV of point responses. No mask is needed.

Coordinates in the CSV are zero-based columns and rows of the decoded, stored
raster, without display rotation. Do not redraw or drop checks after inspection.
For multiple photos, use different image keys, a common seed and one draw each.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import detectors, fit, fixed_count, prediction
from .audit import quantize
from .design import Plan
from .files import file_sha, read, save, verify
from .history import color_key
from .proposal import areas, cell_ids, choose, probability

FIELDS = ["image", "column", "row", "crack"]
PARTS = ["miss", "gain"]


def from_photo(filename, detector, device):
    with Image.open(filename) as pic:
        im = pic.convert("RGB")
    rgb = np.array(im.resize((256, 256), Image.Resampling.BILINEAR), np.uint8)
    net = detectors.umit(detector, device)
    z = detectors.five_logits(net, rgb[None])[0]
    return color_key(im), (im.height, im.width), rgb, z


def draw(uid, shape, z, expected, draw_id):
    if not 0 < expected < 0.8 * np.prod(shape) or draw_id < 0:
        raise ValueError("Check count or draw ID out of range")
    plan = Plan(expected, draw_id)
    q = probability(z, areas(shape), plan.n)
    return choose(shape, q, plan.key("survey", uid))


def design(uid, shape, z, expected, draw_id, fixed):
    if not fixed:
        return None, draw(uid, shape, z, expected, draw_id)
    if draw_id < 0 or expected < 2:
        raise ValueError("Use a nonnegative draw number and at least two checks")
    return fixed_count.plan(
        shape, z, expected, f"interlace-v1|survey|{uid}|count-{expected}-{draw_id}"
    )


def request(path, uid, shape, rgb, z, expected, draw_id, fixed=False):
    _, loc = design(uid, shape, z, expected, draw_id, fixed)
    path.mkdir(parents=True, exist_ok=False)
    np.savez(path / "inputs.npz", rgb=rgb, z=z)
    save(
        path / "survey.json",
        dict(
            uid=uid,
            height=int(shape[0]),
            width=int(shape[1]),
            expected=expected,
            fixed=fixed,
            draw=draw_id,
            inputs=file_sha(path / "inputs.npz"),
        ),
    )
    with (path / "checks.csv").open("x", newline="", encoding="utf-8") as out:
        wr = csv.writer(out)
        wr.writerow(FIELDS)
        for k in loc.pixel:
            row, col = divmod(int(k), shape[1])
            wr.writerow([uid, col, row, ""])
    return loc


def replies(filename, uid, loc):
    seen = {}
    size = loc.shape
    with filename.open("r", newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != FIELDS:
            raise ValueError(f"Required header: {FIELDS}")
        for row in reader:
            if row["image"] != uid or row["crack"] not in ("0", "1") or None in row:
                raise ValueError(
                    f"Image identifier or binary reply invalid in row {reader.line_num}"
                )
            y, x = int(row["row"]), int(row["column"])
            if not (0 <= y < size[0] and 0 <= x < size[1]):
                raise ValueError("Invalid native pixel")
            k = y * size[1] + x
            if k in seen:
                raise ValueError("Repeated pixel")
            seen[k] = int(row["crack"])
    if set(seen) != set(loc.pixel):
        raise ValueError("Return exactly the requested pixels")
    return np.array([seen[k] for k in loc.pixel], dtype=np.uint8)


def apply(path, csv_path, model, seed, device):
    meta = read(path / "survey.json")
    uid = meta["uid"]
    verify(path / "inputs.npz", meta["inputs"])
    with np.load(path / "inputs.npz", allow_pickle=False) as cache:
        rgb, z = cache["rgb"], cache["z"]
    shape = meta["height"], meta["width"]
    fixed = meta.get("fixed", False)
    group, loc = design(uid, shape, z, meta["expected"], meta["draw"], fixed)
    y = replies(csv_path, uid, loc)
    matched = set()
    for line in Path(__file__).with_name("weights.sha256").read_text().splitlines():
        h, file = line.split()
        if Path(file).stem == f"learned_{seed}":
            verify(model / Path(file).name, h)
            matched.add(Path(file).suffix)
    if matched != {".pt", ".json"}:
        raise ValueError("Model absent in published manifest")
    net = fit.restore(model, "learned", seed, device)
    f = prediction.prepare_features(rgb[None], z[None], device)
    base = quantize(z.astype("float32").mean(axis=0))
    if fixed:
        codes = fixed_count.predict(net, f, [loc], [y], [group])["stratum"][0]
        numbers = fixed_count.audit(areas(shape), base, codes, loc, y)
    else:
        maps, [report] = prediction.survey(net, f, base[None], [loc], [y], fractions={})
        codes = maps["shared"][0]
        numbers = report["shared"]
    return deliver(path, csv_path, seed, meta, loc, y, base, codes, numbers)


def deliver(path, csv_path, seed, meta, loc, y, base, codes, numbers, *, prefix="map"):
    uid = meta["uid"]
    shape = meta["height"], meta["width"]
    fixed = meta.get("fixed", False)
    out = path / f"{prefix}-{seed}"
    out.mkdir(exist_ok=False)
    native = cell_ids(shape)
    mask = codes.ravel()[native] >= 0
    marked = np.zeros(shape, dtype=bool)
    marked.ravel()[loc.pixel] = True
    delivered = mask.astype(np.uint8) * 255
    delivered.ravel()[loc.pixel] = y * 255
    Image.fromarray(delivered).save(out / "marked.png")
    Image.fromarray(marked.astype(np.uint8) * 255).save(out / "inspected.png")
    np.savez_compressed(out / "grids.npz", detector=base, corrected=codes)
    change = int(np.sum(mask & ~marked)) - int(np.sum((base.ravel()[native] >= 0) & ~marked))
    save(
        out / "audit.json",
        dict(
            uid=uid,
            expected=meta["expected"],
            seed=seed,
            draw=meta["draw"],
            design="fixed" if fixed else "independent",
            predictor=prefix,
            sites=int(np.prod(shape)),
            checks=len(y),
            hits=int(y.sum()),
            changed_marked=change,
            saved_background_estimate=numbers["gain_estimate"] - change,
            marked_unchecked=int(np.sum(mask & ~marked)),
            reply_file=file_sha(csv_path),
            **{
                part + "_" + name: numbers[part + "_" + name]
                for name in ("estimate", "diag", "interaction")
                for part in PARTS
                if (part + "_" + name) in numbers
            },
        ),
    )
    return out / "audit.json"


def lot(reports):
    rows = [read(file) for file in reports]
    if not rows or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("One record required per independent photograph")
    if len({r["seed"] for r in rows}) != 1:
        raise ValueError("Use a common fitted state")
    if len({r.get("predictor", "map") for r in rows}) != 1:
        raise ValueError("Use the same predictor for all photos in a lot")
    totals = {
        k: sum(r[k] for r in rows) for k in ("sites", "checks", "hits", "marked_unchecked")
    }
    totals["photos"] = len(rows)
    totals["changed_marked"] = sum(r["changed_marked"] for r in rows)
    totals["estimated_fewer_background_pixels"] = sum(
        r["saved_background_estimate"] for r in rows
    )
    totals["unchecked"] = totals["sites"] - totals["checks"]
    for key in PARTS:
        est = sum(r[key + "_estimate"] for r in rows)
        totals[key] = dict(estimated_pixels=est, per_10000=10000 * est / totals["sites"])
        if all(key + "_diag" in r for r in rows):
            diag = sum(r[key + "_diag"] for r in rows)
            pair = sum(r[key + "_interaction"] for r in rows)
            totals[key].update(
                estimated_squared_error=diag + pair, diagonal=diag, interaction=pair
            )
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    a = commands.add_parser("request", help="Create the blank check sheet")
    a.add_argument("photo", type=Path)
    a.add_argument("checkpoint", type=Path)
    a.add_argument("directory", type=Path)
    size = a.add_mutually_exclusive_group()
    size.add_argument("--expected", type=int, default=128)
    size.add_argument(
        "--exact", type=int, help="Draw exactly this many and omit the query's stratum"
    )
    a.add_argument("--draw", type=int, default=0)
    b = commands.add_parser("map", help="Produce the map and numerical audit")
    b.add_argument("directory", type=Path)
    b.add_argument("csv", type=Path)
    b.add_argument("fitted", type=Path)
    b.add_argument("--seed", type=int, default=0, choices=(0, 1, 2))
    for part in (a, b):
        part.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    c = commands.add_parser("lot", help="Pool the totals of distinct photos")
    c.add_argument("reports", nargs="+", type=Path)
    p = parser.parse_args()
    fit.setup(0)
    if p.mode == "request":
        item = from_photo(p.photo, p.checkpoint, p.device)
        loc = request(
            p.directory,
            *item,
            p.expected if p.exact is None else p.exact,
            p.draw,
            p.exact is not None,
        )
        print("Requested", len(loc.pixel), "pixels in", p.directory / "checks.csv")
    elif p.mode == "map":
        audit = apply(p.directory, p.csv, p.fitted, p.seed, p.device)
        print("Saved", audit)
    else:
        print(json.dumps(lot(p.reports), allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
