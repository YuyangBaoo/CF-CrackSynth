"""Cache the frozen SAM 2.1 Small image features of the source bank only.

The high-resolution features include the two projections evaluated by
forward_image. Keep those projections fixed during mask decoding.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .detectors import sam
from .files import file_sha, save, seq
from .fit import DOMAINS, setup

SHAPES = ((256, 64, 64), (32, 256, 256), (64, 128, 128))
WIDTH = sum(int(np.prod(u)) for u in SHAPES)


@torch.no_grad()
def encode(predictor, images):
    assert images.shape[1:] == (256, 256, 3)
    predictor.set_image_batch([np.ascontiguousarray(im) for im in images])
    f = predictor._features
    xs = [f["image_embed"], *f["high_res_feats"]]
    assert tuple(x.shape[1:] for x in xs) == SHAPES
    return torch.cat([x.flatten(1) for x in xs], dim=1)


def unpack(t):
    arrays = t.split([int(np.prod(u)) for u in SHAPES], 1)
    return tuple(x.reshape(-1, *shape) for x, shape in zip(arrays, SHAPES, strict=True))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("--domains", default="".join(DOMAINS))
    p.add_argument("--block", type=int, default=4)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    setup(0)
    model = sam(a.checkpoint)
    tic = time.monotonic()
    for code in a.domains:
        fn = a.cache / (code + ".npy")
        if fn.is_file() and fn.with_suffix(".json").exists():
            continue
        with np.load(a.source / (code + ".npz")) as pack:
            images = pack["x"]
        tmp = fn.with_suffix(".part.npy")
        m = np.lib.format.open_memmap(
            tmp, mode="w+", shape=(len(images), WIDTH), dtype=np.float16
        )
        for v in seq(len(images), a.block):
            feat = encode(model, images[v]).half().cpu().numpy()
            if not np.isfinite(feat).all():
                raise ValueError("Feature out of range")
            m[v] = feat
            if v.start % 40 == 0:
                print(
                    code,
                    v.stop,
                    len(images),
                    np.abs(feat).max(),
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
        m.flush()
        del m
        tmp.replace(fn)
        save(
            fn.with_suffix(".json"), dict(sha256=file_sha(fn), entries=len(images), width=WIDTH)
        )
        print(code, "done", len(images), round(time.monotonic() - tic, 1), flush=True)


if __name__ == "__main__":
    main()
