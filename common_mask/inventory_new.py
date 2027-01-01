"""Before any answers: identity check, grouping, orientation screen and RGB-only file."""
import csv
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from point_checks.files import array_digest, digest, file_sha, save, verify
from point_checks.history import color_key, sketch
from point_checks.extend_screen import original
from collections_data import Source, ORDER


def historical(root):
    for line in (root / "frozen.sha256").read_text().splitlines():
        value, name = line.split()
        if name.startswith(("previous", "overlap/")):
            verify(root / name, value)
    idx = original(root / "previous.npz", root / "previous2.npz")
    with np.load(root / "previous3.npz") as a:
        assert len(a["uid"]) == 2878
        for u, g in zip(a["uid"].tolist(), a["grid"].tolist(), strict=True):
            key = "second/" + u
            idx.ids.append(key)
            idx.original[u] = key
            idx.grid[g] = key
        idx.T = np.vstack([idx.T, a["sketch"]])
    assert len(idx.T) == len(idx.ids) == 25632
    return idx


def build(root, out):
    idx = historical(root)
    with (root / "overlap/rgb.csv").open(encoding="utf8", newline="") as f:
        syn = {r["rgb"]: r["uid"] for r in csv.DictReader(f)}
    seals = {}
    for k in ORDER:
        folder = out / k
        folder.mkdir(exist_ok=True, parents=True)
        with Source(root / "sources", k) as src:
            def inspect(row):
                im = src.photo(row)
                grid = np.asarray(im.resize((256,256), Image.Resampling.BILINEAR))
                h = digest(im.tobytes())
                row.update(h=im.height, w=im.width, uid=color_key(im), grid=array_digest(grid), rgb=h)
                return grid, sketch(im)
            rows = src.pairs()
            with ThreadPoolExecutor(6) as pool:
                all_signals = list(pool.map(inspect, rows))
        signals, eligible, excluded = [], [], []
        for r, val in zip(rows, all_signals, strict=True):
            if r["rgb"] in syn:
                r.update(reason="equal-synthetic", match=syn[r["rgb"]])
                excluded.append(r)
            else:
                eligible.append(r)
                signals.append(val)
        keep = idx.accept(eligible, np.stack([v[1] for v in signals]))
        used = [eligible[i] for i in keep]
        groups = {v:i for i,v in enumerate(sorted({r["group"] for r in used}))}
        for r in used:
            r["lot"] = groups[r["group"]]
        excluded.extend(r for r in eligible if r.get("reason"))
        assert len(used) + len(excluded) == len(rows)
        x = np.stack([signals[i][0] for i in keep])
        np.save(folder / "rgb.npy", x)
        save(folder / "index.json", dict(panel=k, rows=used, excluded=excluded, grid=array_digest(x)))
        seals[k] = file_sha(folder / "index.json")
        print(k, len(used), len(groups), Counter(r["reason"] for r in excluded), seals[k], flush=True)
        del x, signals, all_signals
    save(out / "photo_seal.json", seals)


if __name__ == "__main__":
    build(Path("."), Path("surveys"))
