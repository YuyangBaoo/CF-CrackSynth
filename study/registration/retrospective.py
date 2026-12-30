"""Matched fits on the 20 exposed directions. Validation selects the input transform once.
Do not use these scores to choose the method for any prospective comparison."""

from pathlib import Path
from scipy.special import expit
import json, hashlib, sys, argparse, multiprocessing as mp, concurrent.futures as cf, time
import numpy as np
import torch
import contexts as q
import paired_changes as c
import generalize as gen
import fastscore as fs, fastregion as fr, reviewload as rv


def subset(folder, t, view):
    a = json.loads((folder / (t + "_sample.json")).read_bytes())
    assert a["role"] == "test"

    def load(k):
        return np.load(folder / (t + "." + k + ".npy"), allow_pickle=False)

    x, y = load("rgb"), load("y")
    assert a["hash256"] == c.digest(y)
    a["x"] = {"rgb": x}
    if view != "rgb":
        a["x"][view] = c.from_uint(x, view, True)
    a["y"] = y
    a["cards"] = y.reshape(len(y), 16, 16, 16, 16).sum((2, 4))
    return a


def cpu(pf, yf, rf, t, reg, cut, action):
    torch.set_num_threads(1)
    p, y = (np.load(k, mmap_mode="r", allow_pickle=False) for k in (pf, yf))
    proba = expit(p)
    rows = [fr.structure(u >= t, v) for u, v in zip(proba, y, strict=True)]
    table = {}
    for j, k in enumerate(("dice", "cldice", "bf1"), 3):
        vals = [r[j] for r in rows if r[j] is not None]
        table[k] = float(np.mean(vals)) if vals else None
        table["n_" + k] = len(vals)
    if reg:
        table["regions"] = fr.region(np.load(rf, mmap_mode="r", allow_pickle=False), proba)
    # Retain counts on the fractional boundary and at the feasible whole threshold separately.
    thr = cut["boundary_score"]
    equal = p == thr
    whole = p > thr
    pos = (1, 2)
    g = y.sum(pos)
    h = (whole & y).sum(pos)
    u = whole.sum(pos) - h
    b = (equal & y).sum(pos)
    v = equal.sum(pos) - b
    assert abs(h.sum() / g.sum() - cut["feasible_recall"]) < 1.0e-10
    assert abs(u.sum() / (y.size - g.sum()) - cut["achieved_fpr"]) < 1.0e-10
    assert abs((h.sum() + b.sum() * cut["tie_fraction"]) / g.sum() - cut["recall"]) < 1.0e-10
    matched = np.stack([h, u, b, v, g], 1).tolist()
    at_fixed = {}
    if action:
        vals = [fr.structure(a, b) for a, b in zip(whole, y)]
        for j, k in enumerate(("dice", "cldice", "bf1"), 3):
            z = [r[j] for r in vals if r[j] is not None]
            at_fixed[k] = float(np.mean(z)) if z else None
            at_fixed["n_" + k] = len(z)
    return table, rows, matched, at_fixed


def complete(tasks, finish=False):
    cf.wait([j[-1] for j in tasks], return_when=cf.ALL_COMPLETED if finish else cf.FIRST_COMPLETED)
    for job in tasks.copy():
        dest, temp, record, res = job
        if res.done():
            table, rows, matched, check = res.result()
            assert abs(table["dice"] - record["operating"]["dice_macro"]) < 1e-10
            record.update(structure=table, images=rows, equal_budget=matched, whole_structure=check)
            q.writeonce(dest, record)
            temp.unlink()
            tasks.remove(job)


def evaluate(ck, r, d, root, scratch, dest, executor, args, jobs):
    t = r["target"]
    raw = q.predict(ck, d["x"][r["view"]], False)
    pred = expit(raw)
    truth = d["y"]
    start = time.monotonic()
    result, boot = fs.metrics(
        truth, raw, parents=d["parents"], draws=2000, seed=9187 + q.D.index(t)
    )
    op = r["source_val"]["threshold"]
    b = dest.with_suffix(".boot.npy")
    if b.exists():
        np.testing.assert_array_equal(boot, np.load(b, allow_pickle=False))
    else:
        np.save(b, boot, allow_pickle=False)
    sub = dict(
        **r,
        score=result,
        op=op,
        operating=fs.deploy(truth, pred, op),
        review=rv.assess(rv.scores_batch(pred), d["cards"]),
        logit_hash=c.digest(raw),
        score_hash=c.digest(pred),
        rounded_probability_score=fs.metrics(truth, pred)
        if r["arm"] in args.compat.split(",")
        else None,
        bootstrap=dict(draws=2000, usable=int(np.isfinite(boot[1:]).sum()), sha256=q.sha(b)),
        role="retrospective",
    )
    pf = scratch / (dest.stem + ".npy")
    np.save(pf, raw, allow_pickle=False)
    use = r["arm"] in args.region.split(",")
    future = executor.submit(
        cpu,
        pf,
        root / (t + ".y.npy"),
        root / (t + ".ref.npy"),
        op,
        use,
        result["budgets"]["0.01"],
        args.structural,
    )
    jobs.append((dest, pf, sub, future))
    return sub


def run(args):
    view = q.selected(args.decision)
    dst = Path(args.out)
    dst.mkdir(exist_ok=True, parents=True)
    temp = dst / "scratch"
    temp.mkdir(exist_ok=True)
    root = Path(args.cache)
    (dst / "scored").mkdir(exist_ok=True)
    jobs = []
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as executor:
        for sid in args.sources:
            source = q.D[int(sid)]
            ctx = q.PairContext(source, dst, view, args.base)
            for tid in args.targets:
                if tid == sid:
                    continue
                target = q.D[int(tid)]
                ctx.bind(target)
                inputs = None
                for seed in map(int, args.seeds):
                    for arm in args.arms.split(","):
                        name = f"{sid}{tid}_{seed}_{arm}.json"
                        path = dst / "fit" / name
                        dest = dst / "scored" / name
                        if dest.exists():
                            assert path.exists() and dest.with_suffix(".boot.npy").exists()
                            continue
                        while len(jobs) >= args.workers * 2:
                            complete(jobs)
                        before = time.monotonic()
                        if inputs is None:
                            inputs = subset(root, target, view)
                        if (
                            path.exists()
                            and args.weights
                            and (
                                Path(args.weights)
                                / (json.loads(path.read_bytes())["state"] + ".pt")
                            ).exists()
                        ):
                            r = json.loads(path.read_bytes())
                            ck = gen.load_state(r, args.weights)
                        else:
                            ck, r = ctx.build(arm, seed)
                            if (
                                args.verify
                                and seed == 0
                                and arm in ("union", "union_shuffle", "direct")
                            ):
                                ref = json.loads(
                                    (Path(args.verify) / f"{sid}{tid}_{arm}.json").read_bytes()
                                )
                                assert r["state"] == ref["train"]["sha256"], name
                                assert r["production"]["inputs"] == ref["production"]["inputs"]
                                r["reproduced"] = True
                            if args.weights and arm in args.save.split(","):
                                gen.store_state(ck, Path(args.weights) / (r["state"] + ".pt"))
                            if path.exists():
                                old = json.loads(path.read_bytes())
                                assert r["state"] == old["state"] and r["view"] == old["view"]
                                r = old
                            else:
                                q.writeonce(path, r)
                        rec = evaluate(ck, r, inputs, root, temp, dest, executor, args, jobs)
                        print(
                            dest.stem,
                            r["state"][:8],
                            *(
                                round(z * 100, 3)
                                for z in (
                                    rec["score"]["budgets"]["0.01"]["recall"],
                                    rec["score"]["ap"],
                                    rec["operating"]["dice_macro"],
                                )
                            ),
                            round(time.monotonic() - before, 2),
                            flush=True,
                        )
                        del rec, ck
                del inputs
            del ctx
        complete(jobs, True)
    assert not jobs
    print("checked", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="exposed")
    ap.add_argument("--out", default="history")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--decision", default="decision.json")
    ap.add_argument("--base", choices=["real", "mix"], default="real")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--verify", default=None)
    ap.add_argument("--compat", default="union,direct,union_shuffle,H_raw,source_raw,v6_raw")
    ap.add_argument("--seeds", default="012")
    ap.add_argument("--sources", default="01234")
    ap.add_argument("--targets", default="01234")
    ap.add_argument("--arms", default="change,direct,shuffle,source,H,v6_unlinked,v6,st,replay")
    ap.add_argument("--save", default="change")
    ap.add_argument("--region", default="change,direct,shuffle,source,H,v6_unlinked,v6,st")
    ap.add_argument("--structural", action="store_true")
    run(ap.parse_args())
