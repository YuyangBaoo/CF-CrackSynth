"""Verify this snapshot without model or image downloads."""

from pathlib import Path
import sys, hashlib, json
from collections import Counter

root = Path(__file__).resolve().parent


def sha(f):
    with Path(f).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(k):
    return json.loads((root / k).read_bytes())


def check():
    rec = load("lock.json")
    for k, h in rec["files"].items():
        path = (root / k).resolve()
        assert root in path.parents and sha(path) == h, k
    for k, file in [
        ("protocol_sha256", "PROTOCOL.md"),
        ("models_sha256", "models.json"),
        ("cohort_sha256", "cohort.json"),
    ]:
        assert rec[k] == rec["files"][file]
    for k, h in rec["core"].items():
        assert sha(root.parent / "records" / k) == h, k
    models = load("models.json")
    domain = rec["sources"]
    assert len(domain) == 5 and models["selection"] == rec["files"]["qualify2.json"]
    arms = ["union", "direct", "union_shuffle"]
    for k, labels in [
        ("common", arms + ["direct_screened", "source", "H", "v6_unlinked", "v6", "st", "replay"]),
        ("strong", arms + ["replay"]),
    ]:
        signatures = set()
        for i, s in enumerate(domain):
            for seed in range(3):
                refs = []
                for arm in labels:
                    name = f"{i}_{seed}_{arm}"
                    signatures.add(name)
                    row = models[k][name]
                    assert (row["arm"], row["seed"], row["source"]) == (arm, seed, s)
                    assert row["cut"] in [i / 100 for i in range(10, 91, 5)]
                    assert row["view"] == ("hybrid" if k == "common" else "rgb")
                    assert all(
                        len(row[t]) == 64 and int(row[t], 16) >= 0
                        for t in ("record", "tensor", "calibration")
                    )
                    refs.append(row["calibration"])
                assert len(set(refs)) == 1
        assert signatures == set(models[k])
        print("Models and cutoffs", k, len(signatures))
    cohort = load("cohort.json")
    assert len(cohort) == len(set(r["name"] for r in cohort)) == 1046
    assert Counter(r["collection"] for r in cohort) == {
        "bridge": 976,
        "bridge_support": 64,
        "nccd": 1,
        "uk": 2,
        "lsu": 3,
    }
    a = load("ground.json")
    assert len(a["test"]) == 112 and len(a["support"]) == 64
    support = {r["image_id"] for r in a["support"]}
    assert not support.intersection(r["image_id"] for r in a["test"])
    gate = load("qualify2.json")
    assert gate["selected"] == "hybrid" and gate["configuration"] == rec["files"]["expansion.json"]
    for lab, d in [("target", "valnew"), ("tut", "union3")]:
        for name, h in gate[lab]["files"].items():
            assert rec["files"][d + "/" + name] == h
    print("Protocol and model inventory verified", sha(root / "lock.json"))


if __name__ == "__main__":
    check()
