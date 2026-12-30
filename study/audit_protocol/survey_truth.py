"""After publishing the query-only verdicts, re-render and unmask the references.
Raw scores and image membership must reproduce the restricted computations.
Full-area ROC and group resampling use a separate histogram/refinement algorithm.
"""

from pathlib import Path
import argparse, sys, time, os, shutil, uuid
import concurrent.futures as cf
import multiprocessing as mp
import numpy as np
from field_stats import measure, save_results, arrayhash, totals
from field_engine import checked, inventory, collect
from one_identity import load, save, digest
from survey_run import roster, models, grid_and_area, output, STREAM, CONTRASTS
from survey_blind import selection
import area_rank as ar


def fast(raw, pos, m):
    # Native mass is constant within each of the two surveys.
    x = raw.reshape(-1)
    y = pos.reshape(-1)
    P = int(y.sum(dtype=np.int64))
    N = m * len(x) - P
    if min(P, N) == 0:
        return np.nan
    # Any crossing must occur by this rank, except for equally scored sites.
    upto = (N // 100 + P) // m + 1
    if upto < len(x):
        value = np.partition(x, len(x) - upto)[len(x) - upto]
        ids = np.flatnonzero(x >= value)
        i = ids[np.argsort(-x[ids], kind="stable")]
    else:
        i = np.argsort(-x, kind="stable")
    cp = np.r_[0, y[i].cumsum(dtype=np.int64)]
    cn = m * np.arange(len(cp), dtype=np.int64) - cp
    j = np.searchsorted(cn, N // 100, side="right") - 1
    xv = x[i]
    target = xv[j]
    a = j
    while a > 0 and xv[a - 1] == target:
        a -= 1
    b = j + 1
    while b < len(xv) and xv[b] == target:
        b += 1
    assert cn[a] * 100 <= N < cn[b] * 100
    return float(
        (cp[a] + (N - 100 * cn[a]) * (int(cp[b]) - int(cp[a])) / (100 * (int(cn[b]) - int(cn[a]))))
        / P
    )


def random_views(raw, p, t, area, seed, rep=128):
    m = int(t[0, 0, 0])
    assert np.all(t == m)
    cut = area // (m * 65536)
    assert 1 <= cut <= len(raw)
    rng = np.random.default_rng(seed)
    a = np.empty(rep, dtype=np.float64)
    for j in range(rep):
        idx = np.sort(rng.choice(len(raw), size=cut, replace=False))
        a[j] = fast(raw[idx], p[idx], m)
    return int(cut), a


def grade(pf, base, base_blind, key, model, out, role):
    start = time.perf_counter()
    raw = np.load(pf, mmap_mode="r")
    d = model["collection"]
    assert arrayhash(raw) == model["logits"]
    meta = load(base / "manifest.json")
    target = out / role / d
    dest = target / (key + ".json")
    p = np.load(base / "pos.npy", mmap_mode="r")
    t = totals(np.load(base / "hw.npy"))
    assert p.shape == t.shape == raw.shape
    assert np.all(p <= t)
    group = meta["groups"]
    arm = model["arm"]
    main = arm in ("union", "direct")
    draws = (
        2000
        if (
            role == "all"
            and arm
            in ("union", "direct", "union_shuffle", "H", "union_self", "one_conf", "one_direct")
        )
        else 0
    )
    seed = STREAM[d] + 200
    identity = digest(base / "manifest.json")
    rpt, boot = ar.evaluate(raw, p, t, parents=group if draws else None, draws=draws, seed=seed)
    rpt.update(model=model, identity=identity, seed_resample=seed)
    rows = measure(raw, p, t, rpt, model["cut"])
    if main and role == "all":
        folder = base_blind / d / key[:3]
        info = load(folder / "result.json")
        area = info["comparisons"]["direct"]["with_probes"]["area"]
        sel, other = selection(base)
        m = int(t[0, 0, 0])
        assert np.all(t == m)
        check = fast(raw, p, m)
        assert abs(check - rpt["cuts"]["0.01"]["r"]) < 1e-11
        for name, idx in [("inspect", sel), ("later", other)]:
            u = raw[idx]
            view = dict(model, logits=arrayhash(u))
            if name == "inspect":
                slab = load(folder / "inspect" / (key + ".json"))
                assert slab["scores"] == view["logits"]
            block, _ = ar.evaluate(u, p[idx], t[idx], draws=0)
            assert abs(fast(u, p[idx], m) - block["cuts"]["0.01"]["r"]) < 1e-11
            block.update(model=view, identity=identity, n=len(idx), scope=name)
            f = out / name / d / (key + ".json")
            if f.exists():
                assert load(f) == block
            else:
                save(f, block)
            del u
        stream = STREAM[d] + 300 + 3 * int(key[0]) + int(key[2])
        n, boots = random_views(raw, p, t, area, stream)
        rpt["random"] = {
            "count": n,
            "stream": stream,
            "draws": len(boots),
            "queried": n * 65536 * m,
            "capacity": area,
        }
        rows["random_recall"] = boots
    rpt["wall"] = time.perf_counter() - start
    save_results(dest, rpt, boot, rows)
    return (
        key,
        round(rpt["cuts"]["0.01"]["r"] * 100, 5),
        round(rpt["ap"]["ap16"] * 100, 5),
        round(rpt["wall"], 2),
    )


def run(args):
    import anchors

    anchors.setup(0)
    blind = Path(args.blind)
    files = checked(args.receipts, args.receipt_hash)
    out = Path(args.out)
    d, role = args.panel, args.role
    assert d in ("tunnel", "sz") and role in ("all", "additional", "strong")
    folder, m, old, book = roster(d, args.inventory)
    report = checked(Path("audit_inputs") / "record.json", args.inventory)
    for name, h in report["test"][d]["reference"].items():
        assert digest(folder / name) == h
    assert len(files) > 120
    for f, h in files.items():
        if f.startswith(d + "/"):
            assert digest(blind / f) == h, f
    boundary = load(blind / d / "cumulative.json")
    assert boundary["panel"]["manifest"] == m
    for r in (role, "inspect", "later"):
        (out / r / d).mkdir(exist_ok=True, parents=True)
    if role == "strong":
        import decoder_freeze as df, decoder_check as dc, generalize as gen

        table = {
            k: ("strong", path, v)
            for k, path, v in inventory(
                "strong", old, book, d, ["original", "union", "direct", "union_shuffle", "replay"]
            )
        }
        assert len(table) == 61
        net, head, orig = df.prepare()
        assert anchors.state_hash(orig) == load("models.json")["original"]["tail"]
        xx = np.load(folder / "x.npy", mmap_mode="c")
        assert digest(folder / "x.npy") == checked(folder / "manifest.json", m)["files"]["x"]
        features = dc.features(net, xx, head, host=True)
    else:
        if role == "all":
            arms = sorted({a for v in CONTRASTS.values() for a in v})
            table = models(d, old, book, arms)
        else:
            table = {
                k: ("common", path, v)
                for k, path, v in inventory(
                    "common",
                    old,
                    book,
                    d,
                    ["source", "st", "replay", "direct_screened", "v6", "v6_unlinked"],
                )
            }
            assert len(table) == 90
        grid, t = grid_and_area(folder, m, d)
        assert arrayhash(grid) == boundary["panel"]["processed"]
        del t
    active = Path(args.scratch) / ("verify_" + uuid.uuid4().hex[:15])
    active.mkdir()
    assert shutil.disk_usage(active).free > boundary["panel"]["samples"] * 65536 * 4 * (
        args.workers + 2
    )
    jobs = []
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for n, (key, (scope, base, v)) in enumerate(sorted(table.items()), 1):
            dest = out / role / d / (key + ".json")
            meta = dict(
                **v, scope=scope, collection=d, locked=args.inventory, release=args.receipt_hash
            )
            if dest.exists():
                prior = load(dest)
                assert (
                    prior["identity"] == m
                    and digest(dest.with_suffix(".npz")) == prior["rows_sha256"]
                )
                assert all(prior["model"][k] == x for k, x in meta.items())
                continue
            while len(jobs) >= args.workers + 1:
                collect(jobs)
            if role == "strong":
                state = gen.load_state({"state": v["tensor"]}, base) if base is not None else orig
                assert anchors.state_hash(state) == v["tensor"]
                head.load_state_dict(state)
                raw = dc.predict(head, features)
            else:
                raw = output(key, v, base, grid)
            meta["logits"] = arrayhash(raw)
            if role == "all":
                item = load(blind / d / key[:3] / (key + ".json"))
                assert item["scores"] == meta["logits"] and item["tensor"] == meta["tensor"]
            pf = active / (key + ".npy")
            with pf.open("xb") as f:
                np.save(f, raw, allow_pickle=False)
            del raw
            jobs.append((pool.submit(grade, pf, folder, blind, key, meta, out, role), pf))
            print("forward", d, role, n, len(table), key, flush=True)
        collect(jobs, True)
    assert not jobs
    active.rmdir()
    print("complete", role, d, len(table), flush=True)


if __name__ == "__main__":
    q = argparse.ArgumentParser()
    for k in ("panel", "role", "inventory", "receipts", "receipt_hash", "blind", "out"):
        q.add_argument(k)
    q.add_argument("--scratch", default="/dev/shm")
    q.add_argument("--workers", type=int, default=2)
    run(q.parse_args())
