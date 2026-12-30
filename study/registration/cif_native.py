"""After fitting, audit previously unused provider masks of exactly 64 training crops.
For each crop retain both the nearest grid and area counts. No names of people or sites.
"""

import json, hashlib, sys, io
from pathlib import Path
from PIL import Image
import numpy as np
import duckdb
import cif_full as cf, native_scores as ns


def select(path):
    rows = json.loads((path / "rgb.json").read_bytes())
    ok = [r for r in rows if min(r["width"], r["height"]) >= 1024]
    assert len(rows) == 380 and len(ok) == 336
    chosen = sorted(ok, key=lambda r: cf.digest("pairs/dec30/" + r["uid"]))[:64]
    items = [r["uid"] for r in chosen]
    rgb = np.stack([np.load(path / r["rgb"], allow_pickle=False) for r in chosen])
    assert rgb.shape == (64, 256, 256, 3)
    return items, {r["uid"]: r for r in chosen}, hashlib.sha256(rgb.tobytes()).hexdigest()


def run(root, folder, dest):
    ids, rows, rgb = select(Path(root))
    con = duckdb.connect(":memory:")
    con.execute("SET threads=1")
    con.execute("SET memory_limit='1GB'")
    masks = {}
    counts = {}
    try:
        for rec in cf.fixed()["train_full"]:
            f = cf.verify(Path(folder) / Path(rec["path"]).name, rec)
            reader = con.execute("SELECT image_id,objects FROM read_parquet(?)", [str(f)])
            while True:
                item = reader.fetchone()
                if item is None:
                    break
                uid = "cif/" + str(item[0])
                if uid not in rows:
                    continue
                r = rows[uid]
                assert r["shard"] == f.stem and uid not in masks
                y, v = cf.reference(item[1], r["height"], r["width"])
                j, i, h, w = r["crop"]
                assert j >= 0 and i >= 0 and h == w == 1024
                tile = (y & v)[j : j + h, i : i + w]
                valid = v[j : j + h, i : i + w]
                assert tile.shape == (1024, 1024) and valid.all(), (
                    "crowd",
                    uid,
                    int((~valid).sum()),
                )
                counts[uid] = ns.encode_mask(tile)
                masks[uid] = np.asarray(
                    Image.fromarray(tile).resize((256, 256), Image.Resampling.NEAREST), bool
                )
            print(len(masks), flush=True)
    finally:
        con.close()
    assert set(masks) == set(ids)
    native = np.stack([counts[k] for k in ids])
    grid = np.stack([masks[k] for k in ids])
    print(
        len(ids),
        rgb,
        int((native.sum((1, 2)) > 0).sum()),
        int(native.sum()),
        int(grid.sum()),
        flush=True,
    )
    with open(dest, "xb") as f:
        np.savez_compressed(f, ids=ids, rgb=rgb, label=grid, positive=native)


if __name__ == "__main__":
    run(*sys.argv[1:])
