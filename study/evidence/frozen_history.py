"""Measure the common-carrier and public-checkpoint fits on exposed domains without refitting.
Preserves original supervised sources, same-image exclusion, score precision and bootstraps.
"""

import argparse, json, time
from pathlib import Path
import concurrent.futures as cf, multiprocessing as mp
import numpy as np
import torch
from scipy.special import expit
import anchors, contexts as q, paired_changes as c
import fastscore as fs, reviewload as rv, retrospective as rt, generalize as gen
import decoder_freeze as df, decoder_check as dc


def measure(r, raw, d, root, temp, dest, executor, jobs, args):
    t = r["target"]
    proba = expit(raw)
    gt = d["y"]
    score, draws = fs.metrics(gt, raw, parents=d["parents"], draws=2000, seed=9187 + q.D.index(t))
    op = r["source_val"]["threshold"]
    bf = dest.with_suffix(".boot.npy")
    if bf.exists():
        np.testing.assert_array_equal(np.load(bf, allow_pickle=False), draws)
    else:
        np.save(bf, draws, allow_pickle=False)
    rec = dict(
        **r,
        score=score,
        op=op,
        operating=fs.deploy(gt, proba, op),
        review=rv.assess(rv.scores_batch(proba), d["cards"]),
        logit_hash=c.digest(raw),
        score_hash=c.digest(proba),
        bootstrap=dict(draws=2000, usable=int(np.isfinite(draws[1:]).sum()), sha256=q.sha(bf)),
        role="retrospective, common carriers",
    )
    path = temp / (dest.stem + ".npy")
    with path.open("wb") as f:
        np.save(f, raw, allow_pickle=False)
    future = executor.submit(
        rt.cpu,
        path,
        root / (t + ".y.npy"),
        root / (t + ".ref.npy"),
        op,
        r["arm"] in args.region.split(","),
        score["budgets"]["0.01"],
        True,
    )
    jobs.append((dest, path, rec, future))
    return score


def read(f):
    return json.loads(Path(f).read_bytes())


def main(args):
    batch = args.family
    root = Path(args.inputs)
    dst = Path(args.out)
    temp = Path(args.scratch) / ("retrospective_" + dst.name)
    temp.mkdir(exist_ok=True)
    (dst / "scored").mkdir(parents=True, exist_ok=True)
    inventory = read("models.json")
    anchors.setup(0)
    if batch == "strong":
        net, head, original = df.prepare()
    tasks = []
    arms = args.arms.split(",")
    rec = Path(batch) / "fit"
    weights = Path("frozen") if batch == "common" else Path(batch) / "weights"
    with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn")) as pool:
        for tid in args.targets:
            t = q.D[int(tid)]
            d = rt.subset(root, t, "hybrid" if batch != "strong" else "rgb")
            if batch == "strong":
                head.load_state_dict(original)
                feat = dc.features(net, d["x"]["rgb"], head, host=True)
            for sid in args.sources:
                if sid == tid:
                    continue
                for seed in map(int, args.seeds):
                    for arm in arms:
                        key = f"{sid}_{seed}_{arm}"
                        dest = dst / "scored" / (sid + tid + f"_{seed}_" + arm + ".json")
                        if dest.exists():
                            assert read(dest)["bootstrap"]["sha256"] == q.sha(
                                dest.with_suffix(".boot.npy")
                            )
                            continue
                        while len(tasks) >= args.workers * 2:
                            rt.complete(tasks)
                        begin = time.monotonic()
                        path = rec / (key + ".json")
                        r = read(path)
                        if batch in inventory:
                            assert q.sha(path) == inventory[batch][key]["record"]
                        assert (
                            r["target"] == "tutproxy"
                            and r["arm"] == arm
                            and r["source"] == q.D[int(sid)]
                        )
                        state = gen.load_state(r, weights)
                        if batch == "strong":
                            head.load_state_dict(state)
                            raw = dc.predict(head, feat)
                        else:
                            raw = q.predict(state, d["x"][r["view"]], False)
                        r.update(carrier=r["target"], target=t, family=batch)
                        s = measure(r, raw, d, root, temp, dest, pool, tasks, args)
                        print(
                            dest.stem,
                            round(s["budgets"]["0.01"]["recall"] * 100, 4),
                            round(s["ap"] * 100, 4),
                            round(time.monotonic() - begin, 2),
                            flush=True,
                        )
                        del raw, state
            if batch == "strong":
                del feat
            del d
        rt.complete(tasks, True)
    assert not tasks
    print("finished", batch, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["common", "strong", "mechanism"])
    ap.add_argument("out")
    ap.add_argument("--inputs", default="exposed")
    ap.add_argument("--scratch", default="/dev/shm")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--sources", default="01234")
    ap.add_argument("--targets", default="02341")
    ap.add_argument("--seeds", default="012")
    ap.add_argument("--arms", default="union,direct,union_shuffle,replay")
    ap.add_argument("--region", default="")
    main(ap.parse_args())
