"""Rebuild the whole-tie, one-to-one regional queues for the new common carriers.
All score fields must reproduce the prior cross-domain records exactly.
No new model, training, tuning or region parameter enters this diagnostic.
"""

from pathlib import Path
import concurrent.futures as cf
import multiprocessing as mp
import hashlib, json, time, sys, tempfile
import numpy as np
from one_identity import digest, load

ARMS = "H,direct,union,union_shuffle,direct_screened,source,st,replay,v6_unlinked,v6"


def calculate(temp, yfile, prior, dest):
    import torch
    from fastregion import candidate
    from metrics_ref import ranked_froc

    torch.set_num_threads(1)
    gt = np.load(yfile, mmap_mode="r", allow_pickle=False)
    score = np.load(temp, mmap_mode="r", allow_pickle=False)
    assert gt.shape == (len(score), 512, 512) and score.shape[1:] == (256, 256)
    rec = load(prior)
    n = len(score)
    queues = []
    for i in range(0, n, 8):
        p = torch.from_numpy(np.array(score[i : i + 8]))[:, None]
        s = torch.nn.functional.interpolate(
            p, size=(512, 512), mode="bilinear", align_corners=False
        )[:, 0].numpy()
        queues.extend(candidate(y, x) for y, x in zip(gt[i : i + 8], s, strict=True))
    result = ranked_froc(queues)
    g = result["n_gt"]
    paths = np.array(result["curve"])
    fp = np.rint(paths[:, 0] * n).astype("i4")
    tp = np.rint(paths[:, 1] * g).astype("i4")
    assert fp[0] == tp[0] == 0 and g > 0 and 0 <= tp[-1] <= g
    assert np.all(np.diff(fp) >= 0) and np.all(np.diff(tp) >= 0)
    assert np.all(np.diff(fp + tp) > 0)
    for r in result["summary"]:
        b = r["allowance"]
        k = np.searchsorted(fp, b * n, side="right") - 1
        i = np.searchsorted(tp, tp[k], side="left")
        assert r["recall"] == int(tp[i]) / g and r["achieved_fppi"] == int(fp[i]) / n
        assert r["proposals_per_image"] == int(tp[i] + fp[i]) / n
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            fp=fp,
            tp=tp,
            n=n,
            g=g,
            prior=digest(prior),
            state=rec["state"],
            logits=rec["logit_hash"],
            scores=rec["score_hash"],
            queue_code=digest(__file__),
        )
    return dest.stem, len(fp), g


def run(
    out, sources="01234", targets="02341", seeds="012", arms=ARMS, workers="3", parent="/dev/shm"
):
    import anchors, contexts as q, paired_changes as c, generalize as gen, retrospective as rt
    from scipy.special import expit

    anchors.setup(0)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    scratch = Path(tempfile.mkdtemp(prefix="crack_queue_", dir=parent))
    jobs = {}

    def collect(ending=False):
        if not jobs:
            return
        for j in cf.wait(jobs, return_when=cf.ALL_COMPLETED if ending else cf.FIRST_COMPLETED).done:
            print(*j.result(), flush=True)
            tmp = jobs.pop(j)
            tmp.unlink()

    cfg = load("models.json")["common"]
    with cf.ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as pool:
        for t in targets:
            target = q.D[int(t)]
            root = Path("exposed")
            data = rt.subset(root, target, "hybrid")
            for s in sources:
                if s == t:
                    continue
                for seed in seeds:
                    for arm in arms.split(","):
                        key = s + "_" + seed + "_" + arm
                        stem = s + t + "_" + seed + "_" + arm
                        prior = Path("past_common/scored") / (stem + ".json")
                        rec = load(prior)
                        dest = out / (stem + ".npz")
                        assert rec["state"] == cfg[key]["tensor"] and rec["target"] == target
                        assert (
                            rec["source"] == q.D[int(s)]
                            and rec["arm"] == arm
                            and rec["seed"] == int(seed)
                        )
                        if dest.exists():
                            with np.load(dest, allow_pickle=False) as v:
                                assert v["prior"].item() == digest(prior) and v[
                                    "queue_code"
                                ].item() == digest(__file__)
                            continue
                        while len(jobs) >= int(workers) + 1:
                            collect()
                        state = gen.load_state(rec, Path("frozen"))
                        raw = q.predict(state, data["x"][rec["view"]], False)
                        assert c.digest(raw) == rec["logit_hash"]
                        prob = expit(raw)
                        assert c.digest(prob) == rec["score_hash"]
                        tmp = scratch / (stem + ".npy")
                        with tmp.open("xb") as f:
                            np.save(f, prob, allow_pickle=False)
                        del raw, prob, state
                        jobs[
                            pool.submit(calculate, tmp, root / (target + ".ref.npy"), prior, dest)
                        ] = tmp
            del data
        collect(True)
    scratch.rmdir()
    print("complete", len(list(out.glob("*.npz"))), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
