"""Summarize local differences between Paired and Confidence on common outputs.
Every state sees the first 64 pairs. Do not treat repeated sites as independent.
"""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

from contrast_check import rows, write_csv

TOTALS = ["pair_abs", "control_abs", "abs_difference", "split_pair_abs"]
PHASES = ["before", "after"]
REGIONS = ["all", "clear"]
CLASSES = ["crack", "sound"]
KEYS = ["phase", "key", "source", "seed", "region", "label"]


def check_counts(x):
    n = x["sites"]
    assert n > 0
    assert all(isinstance(v, (float, int)) and math.isfinite(v) and v >= 0 for v in x.values())
    assert n == x["score_split"] + x["both_high"] + x["both_low"] + x["score_ties"]
    assert n == x["pair_both_up"] + x["pair_both_down"] + x["pair_split"] + x["pair_ties"]
    assert x["change_any"] == x["change_one"] + x["change_both"] <= n
    assert (
        x["change_one"] + 2 * x["change_both"]
        == x["up_instead"] + x["down_instead"] + x["other_up_instead"] + x["other_down_instead"]
    )
    assert x["split_swap"] <= min(x["change_both"], x["score_split"])
    assert 0 <= x["split_pair_abs"] <= x["pair_abs"] + 1e-12
    assert x["abs_difference"] <= x["control_abs"] + x["pair_abs"] + 1e-12


def states(study):
    table = rows(study / "evidence/field/runs.csv")
    t = {}
    for j in table:
        if j["scope"] != "common" or j["arm"] not in ("union", "source"):
            continue
        k = (j["key"].replace("_source", "_union"), "before" if j["arm"] == "source" else "after")
        entry = j["source"], int(j["seed"]), j["tensor"]
        if k in t:
            assert t[k] == entry
        t[k] = entry
    assert len(t) == 30
    return t


def totals(data):
    assert data and all(v.keys() == data[0].keys() for v in data)
    return {k: (math.fsum if k in TOTALS else sum)(v[k] for v in data) for k in sorted(data[0])}


def aggregate(source, study):
    records = []
    by_group = []
    fits = states(study)
    for (key, phase), (src, seed, sha) in sorted(fits.items()):
        path = source / (key + "_" + phase + ".json")
        v = json.loads(path.read_bytes())
        assert [key, phase, sha, src, seed] == [
            v[k] for k in ["key", "phase", "sha", "source", "seed"]
        ]
        assert sorted(v["order"]) == list(range(64))
        series = v["batches"]
        assert [t["batch"] for t in series] == list(range(8))
        order = hashlib.sha256(bytes(v["order"])).hexdigest()
        error = max(t["max_abs_error"] for t in series)
        assert 0 <= error < 2e-13
        records.append(
            dict(
                key=key,
                phase=phase,
                source=src,
                seed=seed,
                state=sha,
                batches=len(series),
                max_abs_error=error,
                order=order,
                inputs=v["inputs"],
                cores=v["cores"],
                support=v["support"],
            )
        )
        for region in REGIONS:
            for lab in CLASSES:
                prefix = region + "/" + lab + "/"
                inputs = [
                    {
                        k[len(prefix) :]: val
                        for k, val in t["counts"].items()
                        if k.startswith(prefix)
                    }
                    for t in series
                ]
                for counts in inputs:
                    check_counts(counts)
                by_group.append(
                    dict(
                        phase=phase,
                        key=key,
                        source=src,
                        seed=seed,
                        region=region,
                        label=lab,
                        **totals(inputs),
                    )
                )
    return records, by_group


def summarize(recs, tab, study):
    fits = states(study)
    assert len(recs) == len(fits) == 30 and len(tab) == 120
    assert {(r["key"], r["phase"]) for r in recs} == set(fits)
    pairs = defaultdict(set)
    for v in recs:
        key = v["key"]
        assert fits[key, v["phase"]] == (v["source"], int(v["seed"]), v["state"])
        assert int(v["batches"]) == 8 and 0 <= float(v["max_abs_error"]) < 2e-13
        pairs[key].add(tuple(v[x] for x in ["order", "inputs", "cores", "support"]))
    assert len(pairs) == 15 and all(len(x) == 1 for x in pairs.values())
    data = {}
    for row in tab:
        j = (row["key"], row["phase"], row["region"], row["label"])
        assert j not in data
        assert fits[j[:2]][:2] == (row["source"], int(row["seed"]))
        data[j] = {k: (float if k in TOTALS else int)(v) for k, v in row.items() if k not in KEYS}
        check_counts(data[j])
    report = dict(
        starts=len(pairs),
        scenes=64,
        pair_occurrences_per_phase=64 * len(pairs),
        batches_per_phase=8 * len(pairs),
        max_abs_error=max(float(v["max_abs_error"]) for v in recs),
    )
    for phase in PHASES:
        for reg in REGIONS:
            for lab in CLASSES:
                sample = [data[k, phase, reg, lab] for k in sorted(pairs)]
                for k, v in zip(sorted(pairs), sample):
                    n = v["sites"]
                    assert (
                        n
                        == data[k, "before", reg, lab]["sites"]
                        <= data[k, phase, "all", lab]["sites"]
                    )
                    assert n <= (127397 if lab == "crack" else 64 * 256 * 256 - 127397)
                total = totals(sample)
                check_counts(total)
                entry = dict(sites=total["sites"])
                for k in [
                    "score_split",
                    "pair_both_down",
                    "pair_both_up",
                    "pair_split",
                    "both_low",
                    "both_high",
                    "change_any",
                    "change_both",
                    "split_swap",
                    "log_differs",
                    "score_ties",
                    "pair_ties",
                ]:
                    per = [100 * t[k] / t["sites"] for t in sample]
                    entry[k] = dict(
                        count=total[k],
                        pct=100 * total[k] / total["sites"],
                        range_pct=[min(per), max(per)],
                    )
                entry["split_share_abs_pct"] = 100 * total["split_pair_abs"] / total["pair_abs"]
                entry["relative_L1_pct"] = 100 * total["abs_difference"] / total["pair_abs"]
                report[phase + "_" + reg + "_" + lab] = entry
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    recs, table = aggregate(args.input, args.study)
    result = summarize(recs, table, args.study)
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out, "probe_states", recs)
    write_csv(args.out, "gradients", table)
    (args.out / "probe_report.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf8"
    )
    print("Starts", result["starts"], "Maximum absolute discrepancy", result["max_abs_error"])
    for ph in PHASES:
        for reg in REGIONS:
            for lab in CLASSES:
                r = result[ph + "_" + reg + "_" + lab]
                print(
                    ph,
                    reg,
                    lab,
                    r["sites"],
                    {
                        k: round(v["pct"], 5) if isinstance(v, dict) else round(v, 5)
                        for k, v in r.items()
                        if k != "sites"
                    },
                )
