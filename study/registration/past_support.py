"""Build a prior RGB identity index for exclusion checks. No annotations read.
Reuses the already public study's two complete panels plus the prior training images.
"""

from pathlib import Path
import json, os, sys, gc, hashlib, io
import numpy as np, duckdb
from PIL import Image, ImageOps


def color_key(im):
    assert im.mode == "RGB"
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def sketch(im):
    v = np.asarray(im.convert("L").resize((24, 24), Image.Resampling.BILINEAR), np.float32).ravel()
    v -= v.mean()
    return v / max(1.0e-6, float(np.linalg.norm(v)))


def run(study, out):
    base = Path(study)
    records = []
    for f in ["historic_id.npz", "train_full_id.npz", "field/deep_id.npz"]:
        with np.load(base / f, allow_pickle=False) as v:
            prefix = Path(f).stem + "/"
            records.extend(
                zip(
                    [prefix + t for t in v["ids"].tolist()],
                    v["digest"].tolist(),
                    v["small"],
                    strict=True,
                )
            )
    print("base", len(records), flush=True)
    table = {}
    for f in ["panelcache/identity.json", "field/identity.json"]:
        for r in json.loads((base / f).read_bytes())["rows"]:
            assert r["uid"] not in table
            table[r["uid"]] = r
    assert len(table) == 1858
    files = sorted(
        [f for d in ["ibm_test", "field_shards"] for f in (base / d).glob("test_full*.parquet")]
    )
    assert len(files) == 76
    con = duckdb.connect(":memory:")
    con.execute("SET threads=1")
    con.execute("SET memory_limit='1GB'")
    try:
        for j, f in enumerate(files):
            stream = con.execute("SELECT image_id, image.bytes FROM read_parquet(?)", [str(f)])
            while True:
                rec = stream.fetchone()
                if rec is None:
                    break
                uid = "cif/" + str(rec[0])
                ref = table.pop(uid)
                assert (
                    f.stem == ref["shard"]
                    and hashlib.sha256(rec[1]).hexdigest() == ref["file_sha256"]
                )
                with Image.open(io.BytesIO(rec[1])) as im:
                    x = (
                        ImageOps.exif_transpose(im) if ref["orientation_rule"] == "display" else im
                    ).convert("RGB")
                    assert x.size == (ref["width"], ref["height"])
                    key = color_key(x)
                    assert key == ref["pixel_sha256"], uid
                    records.append(("cif-test/" + uid, key, sketch(x)))
                    x.close()
            if j % 4 == 0:
                print("verified", j + 1, "of", len(files), len(records), flush=True)
    finally:
        con.close()
    assert not table
    ids, digest, sk = zip(*records)
    assert len(ids) == len(set(ids))
    with open(out, "xb") as f:
        np.savez_compressed(f, ids=np.array(ids), digest=np.array(digest), small=np.stack(sk))
    print("complete", len(ids), len(set(digest)), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
