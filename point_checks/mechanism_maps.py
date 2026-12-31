"""Cross training and test-time point inputs using exactly the original checks."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import (
    context_fit,
    detectors,
    fit,
    fixed_run,
    inventory,
    prediction,
    priors,
    route_maps,
    route_predict,
    sam_train,
)
from .audit import quantize
from .context_bank import planes
from .design import SEEDS
from .files import Maps, array_digest, read, save, seq, verify
from .fixed_count import audit
from .mechanism import class_totals, restore
from .network import distances, look, pool, signs
from .proposal import areas
from .route_inputs import ORDER

TRAIN = ("omit", "counts", "return")
ORIGINAL = {
    "8_omit_omit": "omit",
    "8_return_omit": "drop",
    "8_return_return": "return",
    "8_raw": "eight",
}


def pairings(b):
    if b == 8:
        return [(i, j) for i in TRAIN for j in TRAIN]
    return [("omit", "omit"), ("return", "return")]


ALL = tuple(
    k for b in (8, 4, 2) for k in ([str(b) + "_raw"] + [f"{b}_{i}_{j}" for i, j in pairings(b)])
)
EXTRA = tuple(k for k in ALL if k not in ORIGINAL)
assert len(ALL) == 16 and len(EXTRA) == 12


def score_fields(nets, raw, f, c, strata):
    n, b = raw.shape[:2]
    k = c.cell.size(1)
    by_key = torch.arange(k, device=f.device)
    assert k % b == 0
    result = {pair: torch.zeros((n, 65536), device=f.device) for pair in pairings(b)}
    key = look(f, c.cell)
    values = signs(c.y)
    for j in range(b):
        a = planes(raw[:, j])
        selected = by_key % b == j
        hm = selected.view(1, k).expand(n, -1)
        new = torch.cat((key, look(a, c.cell), hm[..., None]), dim=-1)
        member = strata % b == j
        size = int(member.sum(1).max())
        pos = member.float().topk(size, dim=1).indices
        for sl in seq(size, max(256, 800000 // (n * k))):
            q = pos[:, sl]
            row = torch.cat([look(f, q), look(a, q), torch.ones_like(q[..., None])], dim=-1)
            other = by_key[None, None, :] != strata.gather(1, q)[:, :, None]
            dv = distances(q, c.cell)
            for name, net in nets.items():
                modes = [p[1] for p in result if p[0] == name]
                if not modes:
                    continue
                w = net.weights(row, new, dv, c.valid) * other[..., None]
                for test in modes:
                    if test == "counts":
                        masses = class_totals(w, values, hm, other)
                    elif test == "return":
                        masses = pool(w, values)
                    else:
                        masses = pool(w * (~selected)[None, None, :, None], values)
                    out = net.final(row, masses)
                    result[name, test].scatter_add_(1, q, out * member.gather(1, q))
    out = {f"{b}_{i}_{j}": v.view(n, 256, 256) for (i, j), v in result.items()}
    out[f"{b}_raw"] = route_maps.gather(raw, strata % b)
    return out


def compute(model, dec, feat, net, rgb, z, sites, y, groups):
    device = feat[0].device
    c = prediction.pack(sites, y, device)
    strata = torch.as_tensor(np.asarray(groups).astype("int64"), device=device).flatten(1) % 128
    assert c.valid.all() and c.cell.shape == (len(rgb), 128)
    assert (strata.gather(1, c.cell) == torch.arange(128, device=device)).all()
    f = prediction.prepare_features(rgb, z, device)
    base = torch.as_tensor(z.astype("float32").mean(1), device=device)
    out = {}
    for b in (8, 4, 2):
        raw = route_maps.context(model, dec, feat, base, c.cell, c.y, b)
        for k, v in score_fields(net, raw, f, c, strata).items():
            out[k] = quantize(v.cpu().numpy())
    assert set(out) == set(ALL)
    return out


def directory(args, panel, tag):
    return (args.disk if args.disk and panel == "cali" else args.maps) / panel / tag


def store_block(a, panel, tag, head, rec, data, est):
    disk = Maps(directory(a, panel, tag))
    for s in data:
        for k, vals in data[s].items():
            v = np.concatenate(vals)
            if k in ORIGINAL:
                ref = ORIGINAL[k] + "_" + str(s)
                if rec["seals"][ref] != [len(v), array_digest(v)]:
                    raise ValueError((panel, tag, s, k, "prediction differs from locked run"))
            elif not a.pilot:
                disk.store(k + "_" + str(s), v)
    if not a.pilot:
        assert len(disk.seals) == 36
        save(a.dest / panel / (tag + ".json"), dict(protocol=head, seals=disk.seals, audit=est))


def load_block(a, panel, tag, head):
    log = read(a.dest / panel / (tag + ".json"))
    assert log["protocol"] == head and set(log["seals"]) == {
        k + "_" + str(s) for k in EXTRA for s in SEEDS
    }
    disk = Maps(directory(a, panel, tag))
    disk.seals = log["seals"]
    return disk, log["audit"]


@torch.inference_mode()
def predict(a):
    fit.setup(0)
    seeds = [0] if a.pilot else SEEDS
    encoder = detectors.sam(a.checkpoint)
    model = encoder.model
    dec = {s: sam_train.load_state(model.sam_mask_decoder, a.direct, s) for s in seeds}
    heads = {
        s: {
            k: context_fit.restore(a.routed, k, s) if k != "counts" else restore(a.counts, s)
            for k in TRAIN
        }
        for s in seeds
    }
    manifest = read(a.ledger / "seal.json")
    elapsed = time.monotonic()
    offset = -1
    with ThreadPoolExecutor(2) as pool:
        jobs = []
        for panel in ORDER:
            xroot = a.frames / panel
            rows, x = inventory.load(xroot)
            z = priors.get(xroot)
            info, sites, ys, layout = fixed_run.paths(a.frames, a.queries, panel, 128)
            common = route_predict.headers(a.frames, a.queries, panel)
            assert info == common["sites"]
            for tag, sl in route_predict.blocks(rows):
                offset += 1
                if offset % a.shard[1] != a.shard[0]:
                    continue
                key = panel + "/" + tag
                old = a.ledger / (key + ".json")
                verify(old, manifest[key])
                rec = read(old)
                head = dict(common, start=sl.start, stop=sl.stop)
                assert rec["protocol"] == head
                if (a.dest / (key + ".json")).exists() and not a.pilot:
                    load_block(a, panel, tag, head)
                    continue
                data = {s: {k: [] for k in ALL} for s in seeds}
                est = {s: [] for s in seeds}
                for j in range(sl.start, sl.stop, route_predict.BATCH):
                    part = slice(j, min(sl.stop, j + route_predict.BATCH))
                    rgb, pr = np.array(x[part]), np.array(z[part])
                    base = quantize(pr.astype("float32").mean(1))
                    features = route_maps.embed(encoder, rgb)
                    loc, y = sites[part], ys[part]
                    area = [areas(v.shape) for v in loc]
                    for s in seeds:
                        answers = compute(
                            model, dec[s], features, heads[s], rgb, pr, loc, y, layout[part]
                        )
                        for k in ALL:
                            data[s][k].append(answers[k])
                        for u, (site, t) in enumerate(zip(loc, y, strict=True)):
                            est[s].append(
                                {
                                    k: audit(area[u], base[u], answers[k][u], site, t)[
                                        "miss_estimate"
                                    ]
                                    for k in EXTRA
                                }
                            )
                jobs.append(pool.submit(store_block, a, panel, tag, head, rec, data, est))
                if len(jobs) > 2:
                    jobs.pop(0).result()
                print(
                    panel,
                    tag,
                    sl.stop,
                    len(rows),
                    round(time.monotonic() - elapsed, 2),
                    flush=True,
                )
                if a.pilot:
                    for j in jobs:
                        j.result()
                    print("Pilot matches four original fields for the entire block", flush=True)
                    return
        for j in jobs:
            j.result()


def paths(parser):
    for k in ("frames", "queries", "ledger", "maps", "dest"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--disk", type=Path, help="Optional second scratch location for Cali")
    return parser


if __name__ == "__main__":
    p = paths(argparse.ArgumentParser(description=__doc__))
    for k in ("checkpoint", "direct", "routed", "counts"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--shard", nargs=2, type=int, default=(0, 1))
    p.add_argument("--pilot", action="store_true")
    predict(p.parse_args())
