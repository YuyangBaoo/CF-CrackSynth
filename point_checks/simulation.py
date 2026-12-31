"""Repeated inspection of 64 earlier development photographs. No external test images.

Use --rebuild with the earlier prepared collections to populate a private bank.
Simulate the exact binomial/hypergeometric law given valid and positive native
counts. No simulated draw carries information to any other draw.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .audit import coefficient, quantize
from .files import array_digest, read, save
from .history import EARLIER
from .proposal import Locations, areas, probability

CODES = dict(zip("bmnacszh", EARLIER))
DRAW_COUNT = 512
N = 8


def prepare(source, net, output, key):
    from .detectors import five_logits

    folder = source / CODES[key]
    ids = read(folder / "manifest.json")["ids"]
    ix = sorted(
        range(len(ids)),
        key=lambda i: hashlib.sha256(("v5dev|" + str(ids[i])).encode()).digest(),
    )[:64]

    def get(name):
        return np.load(folder / (name + ".npy"), mmap_mode="r")[ix]

    rgb = get("x")
    total = np.stack([areas(shape) for shape in get("hw")])
    if (folder / "void.npy").is_file():
        total -= get("void")
    y = get("pos")
    assert (y <= total).all()
    logits = five_logits(net, rgb)
    output.mkdir(exist_ok=True, parents=True)
    np.savez(
        output / (key + ".npz"),
        x=rgb[:N],
        pos=y[:N].astype("int32"),
        tot=total[:N].astype("int32"),
        z=logits[:N],
    )


def sampled(y, total, p, rng):
    draws = rng.binomial(total, p).astype("int32")
    selected = draws.ravel() > 0
    observed = np.zeros_like(draws)
    observed.ravel()[selected] = rng.hypergeometric(
        y.ravel()[selected], (total - y).ravel()[selected], draws.ravel()[selected]
    )
    weights = draws.ravel()[selected]
    first = np.repeat(weights.cumsum() - weights, weights)
    high = np.repeat(observed.ravel()[selected], weights)
    index = np.repeat(np.flatnonzero(selected), weights)
    t = (np.arange(len(index)) - first < high).astype("uint8")
    shuf = rng.permutation(len(index))
    index, t = index[shuf], t[shuf]
    sites = Locations(
        (256, 256), np.arange(len(index)), index, p.ravel()[index], rng.random(len(index))
    )
    return sites, t, y - observed


def study(folder, dest, fit, device, key, draws, first=0):
    from .fit import restore
    from .prediction import prepare_features, survey

    net = restore(fit, "learned", 0, device)
    with np.load(folder / (key + ".npz"), allow_pickle=False) as a:
        rgb, y, n, z = [a[k][:N] for k in ("x", "pos", "tot", "z")]
    base = quantize(z.astype("float32").mean(1))
    y, n = y.astype("int32"), n.astype("int32")
    features = prepare_features(rgb, z, device)
    chances = [probability(a, w, 128) for a, w in zip(z, n)]
    dest.mkdir(parents=True, exist_ok=True)
    save(
        dest / (key + ".json"),
        dict(
            source=CODES[key],
            rgb=array_digest(rgb),
            pos=array_digest(y),
            valid=array_digest(n),
            prior=array_digest(z),
            state=0,
            expected=128,
        ),
    )
    for d in range(first, draws):
        target = dest / f"{key}_{d:04}.json"
        if target.is_file():
            continue
        rng = np.random.default_rng(105617 + ord(key) * 53 + d * 5513)
        loc, t, pos = zip(*[sampled(a, b, p, rng) for a, b, p in zip(y, n, chances)])
        rec = []
        # Keep the original three fractions for the first 128 draws.
        splits = dict(quarter=0.25, half=0.50, most=0.80) if d < 128 else {}
        for start in range(0, N, 6):
            v = slice(start, start + 6)
            maps, reports = survey(
                net, features[v], base[v], loc[v], t[v], fractions=splits, counts=n[v]
            )
            for method, code in maps.items():
                for kind in ("miss", "gain"):
                    truth = (np.stack(pos[v]) * coefficient(code, base[v], kind)).sum((1, 2))
                    for r, u in zip(reports, truth):
                        r[method][kind + "_truth"] = int(u)
            rec.extend(reports)
        save(target, dict(domain=key, repetition=d, records=rec))
        if d == first or (d + 1) % 32 == 0:
            print(key, d + 1, flush=True)


def reduce(folder, dest, count=DRAW_COUNT):
    from .summarize import write

    dest.mkdir(exist_ok=True, parents=True)
    rows = []
    for key in CODES:
        signature = read(folder / (key + ".json"))
        assert signature["source"] == CODES[key]
        for d in range(count):
            data = read(folder / f"{key}_{d:04}.json")
            assert (data["domain"], data["repetition"]) == (key, d)
            records = data["records"]
            assert len(records) == N
            total = sum(v["sites"] for v in records)
            scale = 10000.0 / total
            for arm in ["shared", "half", "quarter", "most"] if d < 128 else ["shared"]:
                block = [v[arm] for v in records]
                fields = {
                    k: sum(v[k] for v in block)
                    * scale
                    * (scale if k.endswith(("_diag", "_interaction")) else 1.0)
                    for k in block[0]
                }
                rows.append(
                    dict(
                        code=key,
                        draw=d,
                        method=arm,
                        eligible=total,
                        checks=sum(v["checks"] for v in records),
                        hits=sum(v["hits"] for v in records),
                        **fields,
                    )
                )
    write(dest / "draws.csv", rows)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--fitted", type=Path)
    p.add_argument("--rebuild", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--codes", default="".join(CODES))
    p.add_argument("--device", default="cuda")
    p.add_argument("--draws", type=int, default=DRAW_COUNT)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--reduce", type=Path)
    args = p.parse_args()
    if args.reduce:
        reduce(args.output, args.reduce, args.draws)
        return
    from .fit import setup

    setup(0)
    if args.rebuild:
        from .detectors import umit

        u = umit(args.checkpoint, args.device)
        for tag in args.codes:
            prepare(args.rebuild, u, args.bank, tag)
        return
    for tag in args.codes:
        study(args.bank, args.output, args.fitted, args.device, tag, args.draws, args.first)


if __name__ == "__main__":
    main()
