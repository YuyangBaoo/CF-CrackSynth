"""Pair components at the largest attainable common false-alarm count.
Both models must actually reach that count by taking complete score ties.
The input consists of the queue paths produced by common_queue.py.
"""

from pathlib import Path
import csv, sys, json
import numpy as np
from survey_verify import csvout
from one_identity import load, digest

GROUPS = {
    "hard": ("H", "union"),
    "direct": ("direct", "union"),
    "shuffled": ("union_shuffle", "union"),
    "screen": ("direct_screened", "union"),
    "oldhard": ("H", "v6"),
    "insertion": ("v6_unlinked", "v6"),
    "replay": ("replay", "union"),
    "self": ("st", "union"),
    "start": ("source", "union"),
    "four": ("H", "direct", "union_shuffle", "union"),
}
DIRS = [a + b for a in "01234" for b in "01234" if a != b]


def checks(root, name, prior):
    p = Path(root) / (name + ".npz")
    with np.load(p, allow_pickle=False) as q:
        assert q["queue_code"].item() == digest("common_queue.py")
        if prior:
            ref = Path(prior) / (name + ".json")
            m = load(ref)
            assert q["prior"].item() == digest(ref)
            assert (
                q["state"].item() == m["state"]
                and q["logits"].item() == m["logit_hash"]
                and q["scores"].item() == m["score_hash"]
            )
        x, y = q["fp"], q["tp"]
        n, g = int(q["n"]), int(q["g"])
    assert x[0] == y[0] == 0 and len(x) == len(y) and len(x) > 0
    assert np.all(np.diff(x) >= 0) and np.all(np.diff(y) >= 0) and np.all(np.diff(x + y) > 0)
    assert n > 0 and g > 0 and y[-1] <= g
    return x, y, n, g


def run(where, out, prior=None):
    out = Path(out)
    out.mkdir(exist_ok=False, parents=True)
    data = []
    arms = sorted({a for block in GROUPS.values() for a in block})
    assert len(arms) == 10
    for d in DIRS:
        for j in range(3):
            ns = d + "_" + str(j) + "_"
            base = {a: checks(where, ns + a, prior) for a in arms}
            assert len({v[2:] for v in base.values()}) == 1
            n, g = base["H"][2:]
            for group, items in GROUPS.items():
                shared = np.unique(base[items[0]][0])
                for arm in items[1:]:
                    shared = np.intersect1d(shared, base[arm][0], assume_unique=False)
                assert shared.size and shared[0] == 0
                for b in (1, 2, 3, 4, 5, 6):
                    c = int(shared[np.searchsorted(shared, b * n, side="right") - 1])
                    assert c <= b * n
                    got = {}
                    for a in items:
                        x, y, _, _ = base[a]
                        k = np.searchsorted(x, c, side="right") - 1
                        assert x[k] == c
                        got[a] = int(y[k])
                    for a, t in got.items():
                        data.append(
                            dict(
                                direction=d,
                                seed=j,
                                group=group,
                                ceiling=b,
                                images=n,
                                eligible=g,
                                arm=a,
                                false=c,
                                per_image=c / n,
                                at_cap=int(c == b * n),
                                hit=t,
                                recall=t / g,
                                pp_over_first=100 * (t - got[items[0]]) / g,
                            )
                        )
    csvout(out / "runs.csv", data)
    summaries = []
    for group, items in GROUPS.items():
        for b in (5, 6):
            x = [v for v in data if v["group"] == group and v["ceiling"] == b]
            for a in items:
                aa = [v for v in x if v["arm"] == a]
                assert len(aa) == 60
                avg = {
                    d: np.mean([v["pp_over_first"] for v in aa if v["direction"] == d])
                    for d in DIRS
                }
                for subset in ["all", "no_cfd", *DIRS]:
                    idx = [
                        k
                        for k in DIRS
                        if subset == "all" or (subset == "no_cfd" and k[1] != "3") or k == subset
                    ]
                    current = [v for v in aa if v["direction"] in idx]
                    assert len(current) == 3 * len(idx)
                    summarize = lambda k: float(np.mean([v[k] for v in current]))
                    summaries.append(
                        dict(
                            group=group,
                            budget=b,
                            arm=a,
                            first=items[0],
                            subset=subset,
                            fits=len(current),
                            at_cap=sum(v["at_cap"] for v in current),
                            actual=summarize("per_image"),
                            recall=summarize("recall"),
                            pp=summarize("pp_over_first"),
                            wins=sum(int(avg[t] > 0) for t in idx),
                            losses=sum(int(avg[t] < 0) for t in idx),
                        )
                    )
    csvout(out / "summary.csv", summaries)
    print(len(data), len(summaries), flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
