"""Evaluation of the development gate written in later_profile_plan.json before training.
Only compare grouped validation directions and actually read all archived prediction hashes.
"""

import json, sys, csv
from pathlib import Path
import numpy as np


def check(f, extra=""):
    root = Path(f)
    arms = (
        "union direct union_shuffle union_self direct_screened source replay st v6 H diag_full optimistic optimistic_sep optimistic_shuffle evidence evidence_sep evidence_shuffle diag_solo".split()
        + [x for x in extra.split(",") if x]
    )
    table = {}
    checks = {}
    for arm in arms:
        use = []
        for i in range(5):
            r = json.loads((root / f"{i}_0_{arm}.json").read_bytes())
            assert r["view"] == "hybrid" and r["arm"] == arm and r["seed"] == 0
            for j in range(5):
                if i == j:
                    continue
                x = r["dev"][str(j)]
                v = [x["labels"], x["images"], x["P"], x["N"]]
                assert checks.setdefault(j, v) == v
                use.append([x["r1"], x["ap"]])
        table[arm] = 100 * np.array(use)

    def gain(a, b):
        d = table[a] - table[b]
        r, s = d.mean(0)
        return dict(r1=r, ap=s, wins=int(np.count_nonzero(d[:, 0] > 0)))

    means = {k: v.mean(0).tolist() for k, v in table.items()}
    m = {}
    for k in ("optimistic", "evidence"):
        m[k] = {b: gain(k, b) for b in (k + "_sep", k + "_shuffle", "direct", "union_self")}
        m[k]["pass"] = bool(
            all(a["r1"] > 0 and a["ap"] > 0 for a in m[k].values())
            and m[k][k + "_sep"]["r1"] >= 1
            and m[k][k + "_sep"]["wins"] >= 11
        )
    for k in ("diag_solo", "one_conf"):
        if k not in table:
            continue
        m[k] = {b: gain(k, b) for b in ("diag_full", "union_self", "union", "direct")}
        if "one_direct" in table:
            m[k]["one_direct"] = gain(k, "one_direct")
        m[k]["pass"] = bool(
            all(m[k]["diag_full"][z] >= -0.50 and m[k]["direct"][z] > 0 for z in ("r1", "ap"))
        )
    return dict(means=means, gates=m)


if __name__ == "__main__":
    x = check(sys.argv[1], *sys.argv[3:])
    with open(sys.argv[2], "x") as f:
        json.dump(x, f, allow_nan=False, indent=1)
    for key, (r, a) in x["means"].items():
        print(key, round(r, 4), round(a, 4))
    for key, v in x["gates"].items():
        print(key, v["pass"])
