"""Assemble the later transfer panels. Reads documented member pairs from a mechanical roster.
The roster is fixed before any scores, with no use of image contents in assigning membership.
No training or predictions. No orientation correction or conversion to a categorical crack subtype.
"""

from pathlib import Path
from types import SimpleNamespace
from one_identity import digest, load, save, DOMAIN_SIZES, prior_index
from screen_cohort import Prior, Input, raw, panel
from retrieve_cohort import check
from native_scores import encode_mask
from PIL import Image
import io, csv, hashlib, zipfile, sys, json
import numpy as np


def prior(base, plan):
    assert prior_index(base) == plan["prior"]["fields"]
    history = Prior("past.npz")
    for name in ["bridge", "uk", "nccd", "lsu", "bridge_support", "lsu_support"]:
        p = Path(base) / name
        v = load(p / "raw.json")["rows"]
        x = np.load(p / "small.npy", allow_pickle=False)
        assert len(x) == len(v)
        for d, k in zip(v, x):
            assert raw(k) == d["small"]
        items = [
            SimpleNamespace(uid=r["id"], collection=name, key=r["digest"], small=k)
            for r, k in zip(v, x)
        ]
        result = history.extend(name, items, hash_order=True)
        assert len(items) == len(result)
    assert len(history.ids) == 8987 + 6575 + 128
    history.log = []
    return history


def readmask(image):
    # Public binary labels. For lossy JPEG use half range, not all nonzero values.
    a = np.asarray(image.convert("L"))
    n = np.bincount(a.ravel(), minlength=256)
    distinct = set(np.flatnonzero(n).tolist())
    if image.format == "JPEG" and (a.max() >= 128 or a.max() < 32):
        y = a >= 128
        tag = "JPEG >=128"
    elif distinct <= {0, 1}:
        y = a == 1
        tag = "binary 0/1 or empty"
    elif distinct <= {0, 255}:
        y = a == 255
        tag = "binary 0/255"
    else:
        raise ValueError(
            ("ambiguity in binary reference", image.mode, image.format, sorted(distinct)[:15])
        )
    return y, n, tag


def decode(archive, names, collection, base, previous):
    assert len(names) == DOMAIN_SIZES[collection]
    uids = [r["uid"] for r in names]
    assert uids == sorted(set(uids))
    assert len({n[k] for n in names for k in ("image", "mask")}) == 2 * len(uids)
    if collection == "concrete":
        assert uids == [f"image_{k:03d}" for k in range(1, 380)]
    with zipfile.ZipFile(archive) as z:
        files = z.namelist()
        requested = {r[n] for r in names for n in ("image", "mask")}
        assert all(
            files.count(f) == 1 and not f.startswith("/") and ".." not in Path(f).parts
            for f in requested
        )

        def read(r, field):
            key = r[field]
            assert z.getinfo(key).file_size < 300 * 1024**2
            return Image.open(io.BytesIO(z.read(key)))

        # No masks are opened during screening.
        items = []
        for r in names:
            with read(r, "image") as im:
                orient = int(im.getexif().get(274, 1))
                x = im.convert("RGB")
                if collection == "concrete":
                    assert x.size == (512, 512)
                items.append(Input(r["uid"], collection, x, meta=dict(orientation=orient)))
        selected = previous.extend(collection, items)
        assert len(selected) >= 1
        panel(base, collection, selected)
        home = Path(base) / collection
        ans = {"manifest": digest(home / "manifest.json"), "n": len(selected)}
        bykey = {r["uid"]: r for r in names}
        full = collection == "concrete"
        grids = {"pos": np.empty((len(selected), 256, 256), np.uint16)}
        if full:
            grids["native_x"] = np.empty((len(selected), 512, 512, 3), np.uint8)
            grids["native_y"] = np.empty((len(selected), 512, 512), np.bool_)
        frequencies = np.zeros(256, np.int64)
        encoding = {}
        stats = []
        for j, s in enumerate(selected):
            r = bykey[s.uid]
            with read(r, "mask") as image:
                assert (image.height, image.width) == s.full_size
                y, n, rule = readmask(image)
            encoding[rule] = encoding.get(rule, 0) + 1
            frequencies += n
            grids["pos"][j] = encode_mask(y)
            if full:
                with read(r, "image") as im:
                    grids["native_x"][j] = np.asarray(im.convert("RGB"))
                grids["native_y"][j] = y
            stats.append([s.uid, int(y.sum()), int(y.size), rule])
        assert sum(v[1] for v in stats) < 0.5 * sum(v[2] for v in stats), (
            "Verify foreground polarity"
        )
        ans["reference"] = {}
        for key, x in grids.items():
            f = home / (key + ".npy")
            with f.open("xb") as h:
                np.save(h, x, allow_pickle=False)
            ans["reference"][f.name] = digest(f)
        save(home / "encoding.json", dict(rules=encoding, counts=frequencies.tolist(), rows=stats))
        ans["encoding"] = digest(home / "encoding.json")
        ans["positive"] = sum(1 for r in stats if r[1])
        ans["negative"] = len(selected) - ans["positive"]
        ans["pixels"] = sum(v[1] for v in stats)
        ans["native_pixels"] = sum(v[2] for v in stats)
        print(
            collection,
            ans["positive"],
            ans["negative"],
            encoding,
            ans["pixels"] / ans["native_pixels"],
            flush=True,
        )
        return ans


def run(lock_digest, base, roster, inputs, output):
    assert digest("one_lock.json") == lock_digest
    plan = load("one_lock.json")
    assert (
        digest("one_sources.json") == plan["cohort_sha256"]
        and digest(__file__) == plan["files"]["one_reader.py"]
    )
    history = prior(base, plan)
    archives = load("one_sources.json")
    with Path(roster).open("r", encoding="utf-8-sig", newline="") as h:
        names = list(csv.DictReader(h))
    assert set(r["collection"] for r in names) == set(DOMAIN_SIZES)
    dest = Path(output)
    dest.mkdir(exist_ok=False)
    report = dict(
        planned=lock_digest, roster=digest(roster), test={}, archives={}, indexes=len(history.ids)
    )
    for group in DOMAIN_SIZES:
        [r] = [rec for rec in archives if rec["collection"] == group]
        path = Path(inputs) / group / r["name"]
        assert check(path, r)
        report["archives"][group] = digest(path)
        report["test"][group] = decode(
            path, [v for v in names if v["collection"] == group], group, dest, history
        )
    with (dest / "eligibility.csv").open("x", encoding="utf8", newline="") as h:
        w = csv.DictWriter(h, fieldnames=history.log[0].keys())
        w.writeheader()
        w.writerows(history.log)
    report["eligibility"] = digest(dest / "eligibility.csv")
    save(dest / "roster.json", report)
    print(digest(dest / "roster.json"))


if __name__ == "__main__":
    run(*sys.argv[1:])
