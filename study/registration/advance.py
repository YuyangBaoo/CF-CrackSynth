"""Evaluate the declared expansion check, retaining both negative and positive comparisons."""

import hashlib, json, sys, itertools
from pathlib import Path
import numpy as np

arms = ("union", "direct", "union_shuffle")
directions = [str(i) + str(j) for i in range(5) for j in range(5) if i != j]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(path, tut):
    rows = {}
    files = {}
    ledger = {}
    for p in sorted(Path(path).glob("*.json")):
        v = json.loads(p.read_bytes())
        if v["arm"] not in arms:
            continue
        assert v["seed"] == 0
        files[p.name] = sha(p)
        rec = v["arm"]
        if tut:
            assert (
                v["config"]["upper"] == 2.7
                and v["config"]["view"] == "hybrid"
                and v["config"]["carrier"] == "tut"
            )
            cells = {s: b["hybrid"] for s, b in v["val"].items()}
            bank = v["info"]
        else:
            assert v["config"] == sha(Path("expansion.json"))
            cells = {p.stem[:2]: v}
            bank = v["production"]
        for d, k in cells.items():
            assert (d, rec) not in rows
            assert ledger.setdefault(d, bank) == bank
            rows[(d, rec)] = [k["r1"], k["ap"]]
    assert len(rows) == 60
    grid = np.array([[rows[d, a] for d in directions] for a in arms]) * 100
    summary = {k: dict(zip(("r1", "ap"), v.mean(0).tolist())) for k, v in zip(arms, grid)}
    gain = {}
    good = True
    for a, z in zip(arms[1:], grid[1:]):
        delta = grid[0] - z
        r, p = delta.mean(0)
        wins = int(np.sum(delta[:, 0] > 0))
        criterion = bool(r >= 1 and p > 0 and wins >= 11)
        good &= criterion
        gain[a] = dict(
            r1_pp=r,
            ap_pp=p,
            wins=wins,
            passed=criterion,
            omit_one_target=[
                float(np.mean(delta[[d[1] != str(j) for d in directions], 0])) for j in range(5)
            ],
        )
    print(path, "pass", good)
    for k, v in summary.items():
        print(k, "r1 AP", np.round(list(v.values()), 3))
    for k, v in gain.items():
        print(k, "wins", v["wins"], "gains", round(v["r1_pp"], 2), round(v["ap_pp"], 2))
    return dict(percent=summary, gain=gain, passed=bool(good), files=files)


def evaluate(a, b):
    outcome = dict(
        configuration=sha(Path("expansion.json")), tut=read(a, True), target=read(b, False)
    )
    outcome["selected"] = (
        "hybrid" if outcome["tut"]["passed"] and outcome["target"]["passed"] else None
    )
    outcome["views"] = {"hybrid": {"qualify": bool(outcome["selected"])}}
    return outcome


if __name__ == "__main__":
    out = evaluate(*sys.argv[1:3])
    with open(sys.argv[3], "x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
