"""Audit the registered scoring inventory. Python 3.11+, no data or models downloaded."""

import csv, hashlib, json, sys, re, collections
from pathlib import Path
from datetime import datetime

HERE = Path(__file__).resolve().parent
INITIAL = HERE.parent / "registration"


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def valid(h):
    return bool(re.fullmatch("[0-9a-f]{64}", h))


def verification(root=HERE, prior=INITIAL):
    priorlock = read(prior / "lock.json")
    old = read(prior / "models.json")
    scoring = read(root / "scoring.json")
    data = read(root / "data.json")
    access = read(root / "access.json")
    assert scoring["models"] == sha(prior / "models.json") == priorlock["models_sha256"]
    assert data["provider"] == priorlock["cohort_sha256"] == sha(prior / "cohort.json")
    assert scoring["data"] == sha(root / "data.json")
    assert scoring["test"] == data["test"]
    assert scoring["lock"] == data["lock"] == access["lock"] == sha(prior / "lock.json")
    assert data["screen"] == sha(root / "eligibility.csv")
    assert access["receipt"] == sha(root / "retrieval.json")
    roster = {(r["collection"], r["name"]): r for r in read(prior / "cohort.json")}
    log = read(root / "retrieval.json")
    assert len(log) == len(roster) == 1046
    for r in log:
        declared = roster.pop((r["collection"], r["name"]))
        assert r["bytes"] == declared["bytes"]
        assert datetime.fromisoformat(r["start"]) > datetime.fromisoformat(access["published"])
        assert datetime.fromisoformat(r["end"]) >= datetime.fromisoformat(r["start"])
        assert valid(r["sha256"]) and r["sha256"] == declared.get("sha256", r["sha256"])
    assert not roster
    with (root / "eligibility.csv").open(encoding="utf-8", newline="") as f:
        cases = list(csv.DictReader(f))
    ids = set()
    names = collections.defaultdict(list)
    for r in cases:
        if r["status"] == "retained":
            assert r["pixels"] not in ids and float(r["max_cosine"]) <= 0.995
            ids.add(r["pixels"])
            names[r["collection"]].append(r["id"])
    for k, n in [("bridge", 975), ("uk", 100), ("lsu", 112), ("nccd", 5388)]:
        panel = data["test"][k]
        assert n == panel["full_provider_roster"] == access["counts"][k]["n"]
        assert panel["n"] == len(names[k]) and names[k] == sorted(set(names[k]))
        assert all(map(valid, [panel["manifest"], panel["archive"], *panel["reference"].values()]))
    assert set(scoring["adapt"]) == set(data["support"]) == {"bridge", "lsu"}
    for k, v in data["support"].items():
        adapted = scoring["adapt"][k]
        assert names[k + "_support"] == v["names"] and len(set(v["names"])) == 64 == v["n"]
        assert v["names"] == sorted(
            v["names"], key=lambda u: hashlib.sha256(("pairs/dec30/" + u).encode()).hexdigest()
        )
        assert (
            adapted["ids"]
            == v["ids"]
            == hashlib.sha256(("\n".join(v["names"]) + "\n").encode()).hexdigest()
        )
        assert adapted["rgb"] == v["rgb"] and valid(v["rgb"])
    common = old["common"]
    for k, batch in list(scoring["adapt"].items()) + [("mechanism", scoring["mechanism"])]:
        if k == "mechanism":
            labels = ["union_self", "direct_kl", "union_local", "clean_bce", "clean_direct"]
        else:
            labels = [
                "union",
                "direct",
                "union_shuffle",
                "source",
                "replay",
                "H",
                "direct_screened",
            ]
        models = batch["models"]
        assert len(models) == 15 * len(labels)
        for j, source in enumerate(priorlock["sources"]):
            for seed in range(3):
                key = f"{j}_{seed}_"
                control = common[key + "source"]
                for arm in labels:
                    v = models[key + arm]
                    assert (v["arm"], v["source"], v["seed"], v["view"]) == (
                        arm,
                        source,
                        seed,
                        "hybrid",
                    )
                    assert v["calibration"] == control["calibration"]
                    assert all(valid(v[k]) for k in ("tensor", "record", "calibration"))
                    assert any(abs(x / 20 - v["cut"]) < 1e-8 for x in range(2, 19))
                    if arm == "source":
                        assert v["tensor"] == control["tensor"] and v["cut"] == control["cut"]
    print(
        "Verified",
        len(log),
        "acquisition records,",
        len(ids),
        "eligible RGB images including support, 285 additional fit entries.",
    )
    print("scoring.json", sha(root / "scoring.json"))


if __name__ == "__main__":
    verification()
