"""Build the exclusion index from the published split inventories and the earlier audit.

This uses only photographs. The resulting numerical sketches are for local
comparison. Publish the exclusion log and hashed identities, not the pictures.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

EARLIER = (
    "panels/bridge",
    "panels/uk",
    "panels/nccd",
    "panels/lsu",
    "new_panels/concrete",
    "new_panels/distress",
    "audit_inputs/sz",
    "audit_inputs/tunnel",
)


def color_key(im):
    assert im.mode == "RGB"
    return hashlib.sha256(str(im.size).encode() + im.tobytes()).hexdigest()


def sketch(im):
    v = np.asarray(
        im.convert("L").resize((24, 24), Image.Resampling.BILINEAR), np.float32
    ).ravel()
    v -= v.mean()
    return v / max(1.0e-6, float(np.linalg.norm(v)))


def build(root, out):
    with np.load(root / "past.npz", allow_pickle=False) as pack:
        ids = pack["ids"].tolist()
        digest = pack["digest"].tolist()
        small = list(pack["small"])
    assert len(ids) == 8987
    cropped = [""] * len(ids)
    for name in EARLIER:
        directory = root / name
        m = json.loads((directory / "manifest.json").read_bytes())
        x = np.load(directory / "x.npy", allow_pickle=False, mmap_mode="r")
        for r, image in zip(m["rows"], x, strict=True):
            grid = hashlib.sha256(image.tobytes()).hexdigest()
            assert grid == r["grid"]
            cropped.append(grid)
            ids.append(name + "/" + str(r["id"]))
            digest.append(r["digest"])
            small.append(sketch(Image.fromarray(image)))
    np.savez_compressed(
        out,
        ids=np.array(ids),
        digest=np.array(digest),
        grid=np.array(cropped),
        small=np.stack(small),
    )
    print("Photographs", len(ids), "unique full-colour digests", len(set(digest)))
    print("Array digest", hashlib.sha256(np.stack(small).tobytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.previous, args.output)
