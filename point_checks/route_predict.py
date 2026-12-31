"""Blind route comparison. This process has no archive or reference argument."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import (
    checks,
    context_fit,
    detectors,
    fit,
    fixed_run,
    inventory,
    priors,
    route_maps,
    sam_train,
)
from .audit import quantize
from .design import SEEDS
from .files import Maps, file_sha, read, save, seq
from .fixed_count import audit
from .proposal import areas
from .route_checks import NAME
from .route_inputs import ORDER
from .route_maps import NAMES

STEP = 32
BATCH = 4


def blocks(rows):
    for s in seq(len(rows), STEP):
        yield f"block_{s.start:04}", s


def headers(images, query, panel):
    item = checks.index(query / panel, "sites")[NAME]
    assert read(images / panel / "prior.json")["values"] == item["prior"]
    a = checks.index(query / panel, "answers")[NAME]
    return dict(panel=panel, sites=item, replies=a["sha"])


def write_one(dest, log, head, data, reports):
    disk = Maps(dest)
    for seed in SEEDS:
        assert set(data[seed]) == set(NAMES)
        for k in NAMES:
            disk.store(k + "_" + str(seed), np.concatenate(data[seed][k]))
    save(log, dict(protocol=head, seals=disk.seals, audit=reports))


def checked(log, map_path, head, verify=False):
    rec = read(log)
    assert rec["protocol"] == head
    n = head["stop"] - head["start"]
    assert len(rec["seals"]) == len(NAMES) * len(SEEDS)
    store = Maps(map_path)
    store.seals = rec["seals"]
    for s in SEEDS:
        assert len(rec["audit"][str(s)]) == n
        for k in NAMES:
            name = k + "_" + str(s)
            assert store.seals[name][0] == n and (map_path / (name + ".zst")).exists()
            if verify:
                store.fetch(name)
    return rec, store


@torch.inference_mode()
def predict(a):
    fit.setup(0)
    encoder = detectors.sam(a.checkpoint)
    model = encoder.model
    dec = {s: sam_train.load_state(model.sam_mask_decoder, a.direct, s) for s in SEEDS}
    point = {s: fit.restore(a.fitted, "learned", s) for s in SEEDS}
    heads = {
        s: {k: context_fit.restore(a.routed, k, s) for k in context_fit.ROUTES} for s in SEEDS
    }
    offset = 0
    tic = time.perf_counter()
    total = 0
    with ThreadPoolExecutor(2) as pool:
        pending = []
        for panel in ORDER:
            root = a.frames / panel
            rows, x = inventory.load(root)
            z = priors.get(root)
            info, sites, ys, layout = fixed_run.paths(a.frames, a.queries, panel, 128)
            common = headers(a.frames, a.queries, panel)
            assert info == common["sites"]
            for tag, sl in blocks(rows):
                offset += 1
                if (offset - 1) % a.shard[1] != a.shard[0]:
                    continue
                head = dict(common, start=sl.start, stop=sl.stop)
                out = a.maps / panel / tag
                log = a.ledger / panel / (tag + ".json")
                if log.exists():
                    checked(log, out, head)
                    continue
                data = {s: {k: [] for k in NAMES} for s in SEEDS}
                reports = {s: [] for s in SEEDS}
                for j in range(sl.start, sl.stop, BATCH):
                    part = slice(j, min(sl.stop, j + BATCH))
                    rgb = np.array(x[part])
                    prior = np.array(z[part])
                    base = quantize(prior.astype("float32").mean(1))
                    features = route_maps.embed(encoder, rgb)
                    loc, y = sites[part], ys[part]
                    ar = [areas(v.shape) for v in loc]
                    for s in SEEDS:
                        maps = route_maps.maps(
                            model,
                            dec[s],
                            features,
                            heads[s],
                            point[s],
                            rgb,
                            prior,
                            loc,
                            y,
                            layout[part],
                        )
                        for k in NAMES:
                            v = maps[k]
                            assert v.shape == (len(loc), 256, 256) and v.dtype == np.int16
                            data[s][k].append(v)
                        for i, (site, t) in enumerate(zip(loc, y, strict=True)):
                            assert len(t) == 128
                            reports[s].append(
                                {
                                    k: audit(ar[i], base[i], maps[k][i], site, t)
                                    for k in NAMES
                                    if k != "all"
                                }
                            )
                pending.append(pool.submit(write_one, out, log, head, data, reports))
                if len(pending) > 2:
                    pending.pop(0).result()
                total += sl.stop - sl.start
                print(
                    panel,
                    sl.stop,
                    len(rows),
                    total,
                    round(time.perf_counter() - tic, 1),
                    flush=True,
                )
                if a.first:
                    for r in pending:
                        r.result()
                    return
        for r in pending:
            r.result()


def seal(a):
    manifest = {}
    for panel in ORDER:
        root = a.frames / panel
        rows, _ = inventory.load(root)
        common = headers(a.frames, a.queries, panel)
        for tag, sl in blocks(rows):
            key = panel + "/" + tag
            f = a.ledger / (key + ".json")
            head = dict(common, start=sl.start, stop=sl.stop)
            checked(f, a.maps / key, head, verify=True)
            manifest[key] = file_sha(f)
        print(panel, len(rows), flush=True)
    out = a.ledger / "seal.json"
    save(out, manifest)
    print("Verified", len(manifest), "blocks", file_sha(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=["predict", "seal"])
    for k in ("frames", "queries", "ledger", "maps"):
        p.add_argument(k, type=Path)
    for k in ("checkpoint", "direct", "fitted", "routed"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    p.add_argument(
        "--first",
        action="store_true",
        help="Stop after writing the first missing complete block",
    )
    a = p.parse_args()
    if a.step == "predict":
        predict(a)
    else:
        seal(a)
