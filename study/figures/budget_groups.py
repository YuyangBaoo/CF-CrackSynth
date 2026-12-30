"""Post hoc, target-wide 1% FPR budgets. Count each filename parent once.

Rebuild all denominators and validate the run-level decision budgets using
the archived study records. No image or checkpoint is needed for this check.
The two cases in Fig. 5 are counted with the rest, without extra weight.
"""

import argparse
import csv
from collections import defaultdict
from fractions import Fraction as Q
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median, mean

import numpy as np

HERE = Path(__file__).resolve().parent
ARMS = {"Hard": "H", "Insert": "v6_unlinked", "Paired": "v6"}


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def build(data, write=False):
    parents = {
        r["uid"]: r["parent"]
        for r in table(data / "catalog/CPENG9187-INDEX.csv")
        if r["role"] == "test"
        and r["dataset"]
        in ("cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack")
    }
    assert len(parents) == 1358 and len(set(parents.values())) == 370
    by_id = defaultdict(dict)
    target_files = defaultdict(list)
    for uid in sorted(parents):
        target_files[uid.split("/")[0]].append(uid)
    archive = (data / "retrospective_scores/A").is_dir()
    ref = {
        (r["source"], r["target"], int(r["seed"]), r["arm"]): r
        for r in table(data / "analysis/A/model.csv")
        if r["arm"] in ARMS.values()
    }
    assert len(ref) == 180
    totals_path = HERE / "test_totals.csv"
    denom_rows = table(totals_path) if totals_path.exists() else []
    declared = {r["uid"]: int(r["positive"]) for r in denom_rows}
    if declared:
        assert len(declared) == len(denom_rows) and set(declared) == set(parents)
    elif not archive or not write:
        raise ValueError(
            "The per-file denominators are missing. Recover them from the full records archive."
        )
    print(
        "Checking against the study table and",
        "all 180 score files." if archive else "the per-file denominators.",
    )
    for r in table(HERE / "at_budget.csv"):
        uid = r["uid"]
        k = (r["source"], uid.split("/")[0], int(r["seed"]), r["method"])
        assert uid in parents and uid not in by_id[k]
        by_id[k][uid] = (int(r["tp"]), int(r["fp"]))
    assert len(by_id) == 180
    exposed = table(HERE / "fixed_cases.csv")
    lookup = {(r["uid"], r["route"], int(r["seed"]), r["method"]): r for r in exposed}
    assert len(exposed) == len(lookup) == 18
    ex = np.load(HERE / "decisions.npz", allow_pickle=False)
    assert set(ex.files) == {r["mask_key"] for r in exposed}
    seen = 0
    fits = {}
    rate, quant = [], []
    den = {}
    total = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for (s, t, seed, method), counts in by_id.items():
        assert s in target_files and t != s and method in ARMS and seed in range(3)
        route = s + "_to_" + t
        f = data / "retrospective_scores/A" / route / f"{ARMS[method]}_{seed}.json"
        archived = ref[s, t, seed, ARMS[method]]
        if archive:
            record = json.loads(f.read_text(encoding="utf8"))
        else:
            item = dict(
                achieved_fpr=float(archived["step_fpr1"]),
                feasible_recall=float(archived["step_r1"]),
                recall=float(archived["r1"]),
            )
            score = dict(
                budgets={"0.01": item},
                npos=int(archived["positives"]),
                nneg=int(archived["negatives"]),
            )
            record = dict(
                score=score,
                source=s,
                target=t,
                role="test",
                arm=archived["arm"],
                seed=seed,
                model=archived["model"],
                images=[[None, declared[u]] for u in target_files[t]],
            )
        score = record["score"]
        assert record["arm"] == ARMS[method] and record["seed"] == seed
        assert (
            record["source"] == s and record["target"] == t and record["role"] == "test"
        )
        assert set(counts) == set(target_files[t])
        op = score["budgets"]["0.01"]
        assert (
            sum(r[1] for r in record["images"])
            == score["npos"]
            == int(archived["positives"])
        )
        assert score["nneg"] == int(archived["negatives"]) and score["npos"] + score[
            "nneg"
        ] == 65536 * len(counts)
        assert record["model"] == archived["model"] and archived["role"] == "historical"
        for k, field in [
            ("achieved_fpr", "step_fpr1"),
            ("feasible_recall", "step_r1"),
            ("recall", "r1"),
        ]:
            assert abs(op[k] - float(archived[field])) < 1.0e-12
        fp = sum(v[1] for v in counts.values())
        tp = sum(v[0] for v in counts.values())
        assert fp / score["nneg"] == op["achieved_fpr"] and fp * 100 <= score["nneg"]
        assert tp / score["npos"] == op["feasible_recall"]
        rate.append(100 * fp / score["nneg"])
        quant.append(abs(100 * tp / score["npos"] - 100 * op["recall"]))
        fits[s, t, seed, method] = (100 * tp / score["npos"], fp)
        for uid, old in zip(target_files[t], record["images"], strict=True):
            n = old[1]
            assert n == den.setdefault(uid, n)
            a, b = counts[uid]
            assert 0 <= a <= n and 0 <= b <= 65536 - n
            x = total[parents[uid]][method]
            x[0] += a
            x[1] += b
            kr = (uid, route, seed, method)
            if kr in lookup:
                z = lookup[kr]
                p = np.unpackbits(ex[z["mask_key"]], axis=1).astype(bool)
                assert (
                    z["model"] == record["model"]
                    and z["mask_sha256"] == sha256(p.tobytes()).hexdigest()
                    and p.sum() == a + b
                    and int(z["files"]) == len(counts)
                )
                assert (a, b, n - a, 65536 - n - b) == tuple(
                    int(z[k]) for k in ("tp", "fp", "fn", "tn")
                )
                assert (tp, fp) == (int(z["target_tp"]), int(z["target_fp"]))
                if archive:
                    assert float(z["threshold"]) == op["feasible_threshold"]
                seen += 1
    for target, added, removed in [("crack500", 53, 51), ("cracktree260", 9, 20)]:
        pairs = {}
        for r in exposed:
            if r["uid"].startswith(target + "/") and r["seed"] == "1":
                pairs[r["method"]] = np.unpackbits(ex[r["mask_key"]], axis=1).astype(
                    bool
                )
        assert len(pairs) == 3
        ins, pa = pairs["Insert"], pairs["Paired"]
        assert ((pa & ~ins).sum(), (ins & ~pa).sum()) == (added, removed)
        print(target, "case decisions changed at seed 1:", int((pa != ins).sum()))
    ex.close()
    if declared:
        assert den == declared
    elif archive:
        print("Full records verified. Creating missing per-file counts.")
        with totals_path.open("x", encoding="utf8", newline="") as target:
            writer = csv.writer(target, lineterminator="\n")
            writer.writerow(("uid", "positive"))
            for uid, n in sorted(den.items()):
                writer.writerow((uid, n))
    assert seen == 18
    weights = defaultdict(int)
    for uid, n in den.items():
        weights[parents[uid]] += 12 * n
    results = []
    for test, base in [("Paired", "Insert"), ("Paired", "Hard"), ("Insert", "Hard")]:
        for target in ["all"] + sorted(target_files):
            delta = []
            other = []
            for parent, z in total.items():
                if target != "all" and not parent.startswith(target + "/"):
                    continue
                net = [a - b for a, b in zip(z[test], z[base], strict=True)]
                if weights[parent]:
                    delta.append((net[0], net[1], 100 * Q(net[0], weights[parent])))
                else:
                    assert net[0] == 0
                    other.append(net[1])
            inc = sum(a > 0 for a, b, r in delta)
            cost = sum(a > 0 and b > 0 for a, b, r in delta)
            loss = sum(a < 0 for a, b, r in delta)
            ties = sum(a == 0 for a, b, r in delta)
            assert inc + loss + ties == len(delta)
            d = [r for a, b, r in delta]
            gains = []
            for (s, t, k, m), value in fits.items():
                if m == test and (target == "all" or t == target):
                    gains.append(value[0] - fits[s, t, k, base][0])
            results.append(
                dict(
                    method=test,
                    comparator=base,
                    target=target,
                    n_positive=len(d),
                    more_hits=inc,
                    same_hits=ties,
                    fewer_hits=loss,
                    both_up=cost,
                    more_hits_no_more_fp=inc - cost,
                    median_recall_change_pp=f"{float(median(d)):.6f}",
                    mean_recall_change_pp=f"{float(mean(d)):.6f}",
                    n_negative=len(other),
                    negative_more_fp=sum(a > 0 for a in other),
                    negative_same_fp=sum(a == 0 for a in other),
                    transfer_mean_whole_groups_pp=f"{mean(gains):.6f}",
                )
            )
    print(
        "180 run totals verified. FPR range (%)",
        min(rate),
        max(rate),
        "maximum absolute change from interpolation (pp)",
        max(quant),
    )
    return results


def check(records, write=None):
    results = build(records, write)
    f = io.StringIO(newline="")
    w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(results)
    target = HERE / "budget_groups.csv"
    if write and not target.exists():
        with target.open("x", encoding="utf8", newline="") as z:
            z.write(f.getvalue())
    assert target.read_text(encoding="utf8") == f.getvalue()
    print(f.getvalue())


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("records", type=Path)
    a.add_argument(
        "--write", action="store_true", help="Create the CSV only if it is absent."
    )
    args = a.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertions enabled.")
    check(args.records, args.write)
