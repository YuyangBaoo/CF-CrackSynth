"""Training and summary checks for the separate diagnostic with known carrier masks.
Only the overlap of artificial negatives and real carrier foreground is counted.
No test photographs or test annotations are opened.
"""

from pathlib import Path
import sys, itertools
import numpy as np
from paired_history import load, save, savecsv, hashfile, ORDER, D

RULES = ("native", "random", "shift", "complete")


def inc(x, n):
    assert len(x) == 2
    return sum(x[:n])


def training(root):
    base = Path(root)
    details = []
    for source, seed in itertools.product(range(5), range(3)):
        prefix = f"{source}_{seed}_"
        ref = None
        anchor = None
        for n, stream, group, control in [
            (1, "one", "single", "one_direct"),
            (2, "two", "common", "direct"),
        ]:
            other = base / group / "fit" / (prefix + control + ".json")
            a = load(other)
            for rule in RULES:
                key = prefix + stream + "_" + rule
                f = base / "labels/fit" / (key + ".json")
                x = load(f)
                assert all(
                    a[k] == x[k]
                    for k in (
                        "source",
                        "target",
                        "seed",
                        "view",
                        "base",
                        "anchor",
                        "carrier_digest",
                        "source_digest",
                    )
                )
                assert [x[k] for k in ("source", "target", "seed", "view", "base", "arm")] == [
                    D[source],
                    "tutproxy",
                    seed,
                    "hybrid",
                    "real",
                    key[4:],
                ]
                assert x["source_val"]["uid_digest"] == a["source_val"]["uid_digest"]
                assert all(
                    x["production"][k] == a["production"][k]
                    for k in ("inputs", "targets", "full_rgb")
                )
                assert all(x["fit"][k] == a["fit"][k] for k in ("batch", "steps", "lr"))
                assert x["state"] == x["fit"]["sha256"] and len(bytes.fromhex(x["state"])) == 32
                assert x["controlled_native"]
                if ref is None:
                    ref = x["audit"]
                    anchor = x["anchor"]
                assert ref == x["audit"] and anchor == x["anchor"]
                assert ref["native"]["n"] == ref["native"]["wrong_removed"]
                assert all(ref[q]["n"] == ref["native"]["n"] for q in RULES[:-1])
                k = rule if rule != "complete" else "native"
                nm = inc(ref[k]["n"], n)
                correct = inc(ref[k]["wrong_removed"], n)
                assert 0 <= correct <= nm
                details.append(
                    dict(
                        source=source,
                        seed=seed,
                        stream=stream,
                        assignment=rule,
                        images=800 * n,
                        wrong_before=nm,
                        wrong_after=nm - correct,
                        relabelled=nm if rule == "complete" else 0,
                        ignored=0 if rule == "complete" else nm,
                        native_in_intervention=correct,
                        other_in_intervention=nm - correct,
                        mask=ref[k]["identity" if n == 2 else "first"],
                        direct=a["state"],
                        diagnostic=x["state"],
                        record=hashfile(f),
                        comparator=hashfile(other),
                    )
                )
    assert len(details) == 120
    summary = []
    for s, rule in itertools.product(("one", "two"), RULES):
        sample = [x for x in details if x["stream"] == s and x["assignment"] == rule]
        assert len(sample) == 15
        sums = {
            k: sum(x[k] for x in sample)
            for k in (
                "images",
                "wrong_before",
                "wrong_after",
                "relabelled",
                "ignored",
                "native_in_intervention",
                "other_in_intervention",
            )
        }
        assert sums["wrong_before"] == sums["native_in_intervention"] + sums["wrong_after"]
        if s == "two":
            assert sums["wrong_before"] == 46819716
        summary.append(dict(stream=s, assignment=rule, **sums))
    return details, summary


def effects(details, summaries):
    rows = []
    for stream, f, control in [
        ("one", "past_single", "one_direct"),
        ("two", "past_common", "direct"),
    ]:
        y = Path(summaries)
        features = []
        for family in [f, "past_labels"]:
            d = load(y / family / "design.json")
            assert d["directions"] == ORDER and d["draws"] == hashfile(y / family / "draws.npy")
            data = np.load(y / family / "draws.npy", allow_pickle=False)
            todo = [control] if family == f else [stream + "_" + k for k in RULES]
            for name in todo:
                features.append(data[:, :, d["arms"].index(name)])
        for a, b in [(1, 0), (1, 2), (1, 3), (4, 0), (4, 1)]:
            delta = features[a] - features[b]
            for target in ["all"] + D:
                idx = [
                    k
                    for k, pair in enumerate(ORDER)
                    if target == "all" or D[int(pair[-1])] == target
                ]
                v = delta[idx].mean((0, 1))
                seed = delta[idx, :, 0].mean(0)
                good = v[1:][np.isfinite(v[1:])]
                assert len(good) > 1800
                lo, hi = np.quantile(good, [0.025, 0.975])
                names = ["direct", *RULES]
                rows.append(
                    dict(
                        stream=stream,
                        target=target,
                        left=names[a],
                        right=names[b],
                        mean=v[0],
                        lo=lo,
                        hi=hi,
                        usable=len(good),
                        wins=int((delta[idx, :, 0].mean(1) > 0).sum()),
                        directions=len(idx),
                        s0=seed[0],
                        s1=seed[1],
                        s2=seed[2],
                    )
                )
    with (Path(summaries) / "past_labels" / "runs.csv").open(encoding="utf8") as h:
        import csv

        observed = {
            (int(x["key"][0]), int(x["seed"]), x["arm"]): x["state"] for x in csv.DictReader(h)
        }
        assert observed == {
            (x["source"], x["seed"], x["stream"] + "_" + x["assignment"]): x["diagnostic"]
            for x in details
        }
    return rows


def main(root, out, summaries=None):
    out = Path(out)
    out.mkdir(exist_ok=True)
    details, summary = training(root)
    savecsv(out / "removed.csv", details)
    savecsv(out / "diagnosis.csv", summary)
    for row in summary:
        print(row["stream"], row["assignment"], row["wrong_before"], row["wrong_after"])
    if summaries:
        r = effects(details, summaries)
        savecsv(out / "effects.csv", r)
        for x in r:
            if x["target"] == "all":
                print(
                    x["stream"],
                    x["left"],
                    x["right"],
                    *[round(x[k] * 100, 3) for k in ["mean", "lo", "hi"]],
                )


if __name__ == "__main__":
    main(*sys.argv[1:])
