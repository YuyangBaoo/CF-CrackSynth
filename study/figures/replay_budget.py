"""Post hoc audit of predictions under the recorded target-wide false-positive budget.

Use the frozen real-only models and score records. No fitting, cutoff search, image
selection by outcome, or per-image recalibration. The two visual examples retain the
IDs and routes of the two earlier case studies. Recompute every transfer and seed.
"""

from pathlib import Path
import argparse
import csv
import hashlib
import json
import sys

import numpy as np


CASES = {
    ("cracktree260", "crack500"): "000800",
    ("s2ds_crack", "cracktree260"): "000021",
}
ARMS = {"H": "Hard", "v6_unlinked": "Insert", "v6": "Paired"}


def sha(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def write(path, rows):
    with path.open("x", encoding="utf8", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_counts(scores, gt, saved):
    import fastscore

    fresh = fastscore.metrics(gt, scores)
    recorded = saved["score"]
    assert abs(fresh["ap"] - recorded["ap"]) < 1e-11
    assert fresh["budgets"] == recorded["budgets"]
    op = recorded["budgets"]["0.01"]
    pred = scores >= op["feasible_threshold"]
    npos = int(gt.sum())
    nneg = gt.size - npos
    fp = int((pred & ~gt).sum())
    tp = int((pred & gt).sum())
    assert fp * 100 <= nneg and fp / nneg == op["achieved_fpr"]
    assert tp / npos == op["feasible_recall"]
    assert int(((scores >= op["boundary_score"]) & ~gt).sum()) * 100 > nneg
    at_source = scores >= saved["cal"]["threshold"]
    assert [int(at_source.sum()), int((at_source & gt).sum())] == [
        saved["operating"]["predicted"],
        saved["operating"]["tp"],
    ]
    old = np.array([r[:3] for r in saved["images"]])
    counts = np.stack(
        [a.sum(axis=(1, 2)) for a in (at_source, gt, at_source & gt)], axis=1
    )
    np.testing.assert_array_equal(counts, old)
    return pred, op, nneg, npos, fp, tp


def capture(args):
    sys.path.insert(0, str(args.core))
    import anchors
    import material
    import matrix
    import ruler
    import trainlab

    args.out.mkdir(parents=True, exist_ok=False)
    raw, data = material.open_archive(args.data)
    examples, ledger, masks = [], [], {}
    with raw, data:
        for target in material.D:
            test_ids, (rgb, gt) = matrix.samples(data, target, "test", labeled=True)
            assert (
                len(test_ids)
                == dict(zip(material.D, [52, 1124, 64, 25, 93], strict=True))[target]
            )
            for source in material.D:
                if source == target:
                    continue
                route = source + "_to_" + target
                print(route, "files", len(gt), flush=True)
                for seed in range(3):
                    anchors.setup(seed)
                    for key, method in ARMS.items():
                        result_file = args.scores / "A" / route / f"{key}_{seed}.json"
                        result = json.loads(result_file.read_text(encoding="utf8"))
                        fit = trainlab.read(
                            args.models / "A" / route / key / f"{seed}.json"
                        )
                        assert (
                            result["model"] == fit["model"] and result["role"] == "test"
                        )
                        assert (result["arm"], result["seed"], result["branch"]) == (
                            key,
                            seed,
                            "A",
                        )
                        state = trainlab.get_state(args.models, fit["model"])
                        net = ruler.prepnet(state)
                        scores = material.predict(net, rgb, batch=8)
                        del net, state
                        pred, op, nneg, npos, fp, tp = verify_counts(scores, gt, result)
                        a = (pred & gt).sum(axis=(1, 2))
                        b = (pred & ~gt).sum(axis=(1, 2))
                        for i, uid in enumerate(test_ids):
                            ledger.append(
                                dict(
                                    source=source,
                                    uid=uid,
                                    seed=seed,
                                    method=method,
                                    tp=int(a[i]),
                                    fp=int(b[i]),
                                )
                            )
                        case = CASES.get((source, target))
                        if case is not None:
                            uid = f"{target}/test/{case}"
                            j = test_ids.index(uid)
                            p, g = pred[j], gt[j]
                            identifier = f"{target}_{case}_{method}_{seed}"
                            masks[identifier] = np.packbits(p, axis=1)
                            examples.append(
                                dict(
                                    route=route,
                                    uid=uid,
                                    seed=seed,
                                    method=method,
                                    model=fit["model"],
                                    files=len(test_ids),
                                    threshold=op["feasible_threshold"],
                                    nneg=nneg,
                                    npos=npos,
                                    target_fp=fp,
                                    target_tp=tp,
                                    target_fpr=fp / nneg,
                                    target_recall=tp / npos,
                                    score_sha256=sha(scores[j]),
                                    mask_sha256=sha(p),
                                    mask_key=identifier,
                                    tp=int(a[j]),
                                    fp=int(b[j]),
                                    fn=int((~p & g).sum()),
                                    tn=int((~p & ~g).sum()),
                                )
                            )
                        del scores, pred
                    print("  seed", seed, "verified all three models", flush=True)
    assert len(ledger) == 1358 * 4 * 3 * 3
    assert len(masks) == len(examples) == 18
    np.savez_compressed(args.out / "decisions.npz", **masks)
    write(args.out / "fixed_cases.csv", examples)
    write(args.out / "at_budget.csv", ledger)
    print(
        "Checked 180 fitted models, three budgets, AP, source cutoffs and photo counts."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("core", "data", "models", "scores", "out"):
        parser.add_argument(item, type=Path)
    if not __debug__:
        raise RuntimeError("Keep assertion checks enabled.")
    capture(parser.parse_args())
