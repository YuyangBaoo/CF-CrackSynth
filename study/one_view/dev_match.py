"""Paired exploratory comparisons restricted to the historical grouped validation data.
Every recorded forecast uses the same quantized view, source start and exact rank metric.
No field data, prior tests, historical test images or labels are read here.
"""

from pathlib import Path
import json, numpy as np, torch, time, sys
import generalize as g, contexts as q, paired_changes as c, anchors, material as m


def rank(z, y):
    assert z.shape == y.shape and y.dtype == bool and np.isfinite(z).all()
    # Two ordered arrays. At each distinct positive cutoff count all negatives at or above it.
    pos = np.sort(z[y])
    neg = np.sort(z[~y])
    n = len(neg)
    p = len(pos)
    a, f = np.unique(pos, return_counts=True)
    h = p - (f.cumsum() - f)
    b = n - np.searchsorted(neg, a)
    ap = np.sum(f * (h / (h + b))) / p
    allowed = n * 0.01
    cut = neg[n - 1 - int(allowed)]
    lt = n - np.searchsorted(neg, cut, side="right")
    ncut = n - lt - np.searchsorted(neg, cut)
    g = (allowed - lt) / ncut
    assert 0 <= g <= 1
    t = p - np.searchsorted(pos, cut, side="right")
    at = p - t - np.searchsorted(pos, cut)
    return dict(
        r1=float((t + g * at) / p), ap=float(ap), P=p, N=n, boundary=float(cut), frac=float(g)
    )


@torch.no_grad()
def run(output, arms, seeds):
    anchors.setup(0)
    dest = Path(output)
    dest.mkdir(exist_ok=True)
    view = q.selected("qualify2.json")
    dev = []
    for target in q.D:
        names, (x, y) = q.cache(target, "val", True)
        dev.append((c.from_uint(x, view, True), y, names))
    count = 0
    for arg in arms.split(","):
        kind, mode = arg.split("/")
        for seed in map(int, seeds):
            for i, source in enumerate(q.D):
                k = f"{i}_{seed}_{mode}.json"
                out = dest / k
                if out.exists():
                    continue
                f = Path(kind) / "fit" / k
                meta = json.loads(f.read_bytes())
                assert meta["source"] == source and meta["arm"] == mode and meta["seed"] == seed
                assert meta["view"] == view
                state = g.load_state(
                    meta, Path("frozen") if kind == "common" else Path(kind) / "weights"
                )
                net = m.model()
                net.load_state_dict(state)
                net.cuda().eval()
                results = {}
                for j, target in enumerate(q.D):
                    if j == i:
                        continue
                    im, gt, names = dev[j]
                    zs = []
                    ps = []
                    for n in range(0, len(im), 12):
                        u = net(m.image_tensor(im[n : n + 12], "cuda"))
                        zs.append(u[:, 0].cpu().numpy())
                        ps.append(u.sigmoid()[:, 0].cpu().numpy())
                    z = np.concatenate(zs)
                    sigmoid_sha = c.digest(np.concatenate(ps))
                    if "dev" in meta:
                        assert sigmoid_sha == meta["dev"][str(j)]["score_hash"]
                    row = rank(z, gt.astype(bool))
                    results[str(j)] = dict(
                        **row,
                        images=len(names),
                        labels=c.digest(gt),
                        logits=c.digest(z),
                        sigmoid=sigmoid_sha,
                    )
                data = dict(
                    state=meta["state"],
                    view=view,
                    fit=k,
                    source=source,
                    seed=seed,
                    arm=mode,
                    dev=results,
                )
                with out.open("x") as f:
                    json.dump(data, f, indent=1)
                count += 1
                print(
                    out.stem,
                    np.round(
                        [100 * np.mean([r[b] for r in results.values()]) for b in ("r1", "ap")], 4
                    ),
                    flush=True,
                )
                del net
            torch.cuda.empty_cache()
    print("complete", count)


if __name__ == "__main__":
    run(*sys.argv[1:])
