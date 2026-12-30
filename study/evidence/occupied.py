"""Follow-up audit only. Match the exact fitted RGB/trace hashes before reading historical training masks.
Audit units are render pairs, overlapping by construction, never independent sample sizes.
"""

import json, sys, csv, os, hashlib
from pathlib import Path
import numpy as np
import torch
import paired_changes as c
import contexts as q
import intervention as it
import transition_math as tm


def nn(z):
    return z.flatten(1).sum(1)


def signed(y, a, b, perm):
    py = c.reindex(y, perm)
    assert torch.equal(b, c.reindex(b, perm))
    label = a.to(torch.int8) - b.to(torch.int8)
    d = nn(label != ((a | y).to(torch.int8) - (b | py).to(torch.int8)))
    e = 2 * nn(y & ~a & ~b & ~py)
    assert torch.equal(d, nn(y & (a ^ b)) + e)
    return d


def retain(a, b, yout, index):
    keys = (
        "m",
        "k",
        "h",
        "native",
        "aligned",
        "direct",
        "xor",
        "shared",
        "trace_area",
        "untouched",
        "maximum",
        "additional",
        "variance",
    )
    z = {
        "m": nn(~b),
        "k": nn(yout & ~b),
        "h": nn(yout & ~a & ~b),
        "native": nn(yout),
        "aligned": nn(yout & (a ^ b)),
        "direct": nn(yout & ~a) + nn(yout & ~b),
        "xor": nn(a ^ b),
        "shared": nn(a & b),
        "trace_area": nn(a) + nn(b),
        "untouched": nn(~a & ~b),
    }
    m, k, h = (z[t] for t in ("m", "k", "h"))
    assert torch.equal(z["direct"], 2 * h + z["aligned"])
    z["maximum"] = 2 * torch.minimum(h, m - k)
    z["additional"] = 2 * h.double() * (m - k) / m.clamp_min(1)
    z["variance"] = (
        4 * h.double() * (m - k) * k * (m - h) / (m.double() ** 2 * (m - 1)).clamp_min(1)
    )
    for name, block in [("shuffled", 0), ("local", 16)]:
        perm = c.assignment(b, index[name], block)
        z[name] = signed(yout, a, b, perm)
        assert ((z[name] - z["aligned"]) <= z["maximum"]).all()
    return {k: v.cpu().numpy() for k, v in z.items()}


@torch.no_grad()
def run(d, p, seed, historical):
    source, target = map(lambda j: q.D[int(j)], d)
    out = Path(p)
    out.mkdir(parents=True, exist_ok=True)
    row = out / f"{d}_{seed}.csv"
    if row.exists():
        return
    meta = json.loads((Path(historical) / "fit" / f"{d}_{seed}_change.json").read_bytes())
    _, (_, sy) = q.cache(source, "train", True)
    ids, x = q.support(target)
    rgb, masks = c.shocks(x, c.basis(sy), seed)
    assert meta["production"]["full_rgb"] == c.digest(rgb) and meta["production"][
        "targets"
    ] == c.digest(masks)
    del rgb
    keys, (im, gt) = q.cache(target, "train", True)
    ix = [keys.index(i) for i in ids]
    assert np.array_equal(im[ix], x)
    sel = it.epochs(64, 800, 70211 + seed)
    native = torch.as_tensor(gt[ix], device="cuda", dtype=torch.bool)[:, None]
    index = {
        k: torch.Generator(device="cuda").manual_seed(513058 + seed) for k in ["shuffled", "local"]
    }
    log = []
    for n in range(0, 800, 8):
        a, b = masks[n : n + 8].unbind(1)
        ind = sel[n : n + 8]
        y = native[ind]
        result = retain(a, b, y, index)
        if n == 0:
            comp = tm.describe(*[t[0].cpu().numpy() for t in (y, a, b)])
            for k in set(comp) & set(result):
                assert abs(result[k][0] - comp[k]) < 1e-6, (k, comp[k], result[k][0])
        for i in range(8):
            v = {k: r[i].item() for k, r in result.items()}
            log.append(
                dict(
                    direction=d,
                    seed=seed,
                    position=n + i,
                    carrier=q.m.sid(ids[ind[i]]),
                    cells=256 * 256,
                    **v,
                )
            )
    tmp = row.with_suffix(".tmp")
    with tmp.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    tmp.rename(row)
    print(
        d,
        seed,
        len(log),
        sum(v["aligned"] for v in log),
        sum(v["shuffled"] for v in log),
        sum(v["local"] for v in log),
    )


if __name__ == "__main__":
    directed = (
        sys.argv[3].split(",")
        if len(sys.argv) > 3
        else [f"{i}{j}" for i in range(5) for j in range(5) if i != j]
    )
    for d in directed:
        for seed in map(int, sys.argv[4] if len(sys.argv) > 4 else "012"):
            run(d, sys.argv[2], seed, sys.argv[1])
