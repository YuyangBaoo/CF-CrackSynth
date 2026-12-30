"""Verify enrollment, hashes and group membership. No images or labels required."""
from pathlib import Path
import csv
import hashlib
import json
import sys
from collections import Counter


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def table(p):
    with p.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def check(root, roster):
    root = Path(root)
    report = load(root / "record.json")
    assert report["history"] == 16300
    assert report["prior"] == "a46486bcdde6897c26110b64d1eb975082e4978e4d2dfe9593e02691ea07e61e"
    assert digest(roster) == report["roster"] == (
        "9326173a7c3ac072e5058704b9cfdea72e95ba4f3b08176b9dd09c5763fe466e"
    )
    assert digest(root / "eligibility.csv") == report["eligibility"]
    pool = table(roster)
    log = table(root / "eligibility.csv")
    assert [(r["collection"], r["uid"]) for r in pool] == [
        (r["collection"], r["id"]) for r in log
    ]
    previous = set()
    for k, n in [("tunnel", 292), ("sz", 1466)]:
        spec = report["test"][k]
        ids = [(r, item) for r, item in zip(pool, log) if r["collection"] == k]
        assert len(ids) == n
        for r, item in ids:
            want = ("equal" if item["same_as"] else
                    "similar" if float(item["max_cosine"]) > 0.995 else "retained")
            assert item["status"] == want
        keep = [(r, item) for r, item in ids if item["status"] == "retained"]
        assert len(keep) == spec["n"]
        m = root / k / "manifest.json"
        assert digest(m) == spec["manifest"]
        data = load(m)
        assert data["collection"] == k
        assert data["n"] == len(keep) == len(data["rows"])
        assert data["ids"] == sorted(set(r["uid"] for r, t in keep))
        assert data["groups"] == [r["block"] for r, t in keep]
        folds = {}
        for row, (r, item) in zip(data["rows"], keep):
            assert row["id"] == r["uid"] and row["digest"] == item["pixels"]
            assert row["digest"] not in previous
            previous.add(row["digest"])
            assert row["group"] == r["block"]
            assert row["source"] == {"origin": r["origin"], "fold": r["fold"]}
            assert sorted(row["size"]) == ([256, 256] if k == "tunnel" else [1024, 1280])
            assert folds.setdefault(row["group"], r["fold"]) == r["fold"]
        assert set(folds.values()) == {"inspect", "later"}
        assert sum(1 for r, t in keep if r["fold"] == "inspect") == spec["inspect"]
        assert set(spec["reference"]) == {"pos.npy", "probes.npz", "inspect.npz"}
        for name, sha in spec["reference"].items():
            assert len(sha) == 64
            if (root / k / name).exists():
                assert digest(root / k / name) == sha
        for name, sha in data["files"].items():
            f = root / k / (name + ".npy")
            if f.exists():
                assert digest(f) == sha
        counts = Counter(t["status"] for r, t in ids)
        print(k, dict(counts), "inspect", spec["inspect"], "blocks", len(folds),
              "inspect blocks", sum(v == "inspect" for v in folds.values()),
              "max retained cosine", round(max(float(t["max_cosine"]) for r, t in keep), 7))
    print("R", digest(root / "record.json"))


if __name__ == "__main__":
    loc = Path(__file__).resolve().parent
    if len(sys.argv) == 1:
        check(loc, loc.parent / "audit_protocol" / "audit_roster.csv")
    else:
        check(Path(sys.argv[1]), Path(sys.argv[2]))
