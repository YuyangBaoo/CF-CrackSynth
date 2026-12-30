"""Validate the pre-acquisition freeze using only files in the public code repository."""

import json, hashlib, sys, csv
from pathlib import Path


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run():
    root = Path(__file__).resolve().parent
    read = lambda f: json.loads(f.read_bytes())
    j = read(root / "survey_lock.json")
    for name, h in j["local"].items():
        assert sha(root / name) == h, name
    for name, h in j["upstream"].items():
        assert sha(root.parent / name) == h, name
    with (root / "audit_roster.csv").open("r", encoding="utf-8", newline="") as f:
        r = list(csv.DictReader(f))
    assert len(r) == 1758
    for d, n in [("tunnel", 292), ("sz", 1466)]:
        subset = [v for v in r if v["collection"] == d]
        assert len(subset) == n and len(set(v["uid"] for v in subset)) == n
        a, b = [set(v["block"] for v in subset if v["fold"] == k) for k in ["inspect", "later"]]
        assert a and b and a.isdisjoint(b)
    sources = read(root.parent / "registration" / "models.json")["common"]
    shared = read(root.parent / "evaluation" / "scoring.json")["mechanism"]["models"]
    own = read(root.parent / "one_view" / "one_states.json")
    marks = set()
    for home, items in [("common", sources), ("mechanism", shared), ("single", own)]:
        for key, v in items.items():
            if v["arm"] in j["arms"][home]:
                assert key not in marks
                marks.add(key)
                assert j["locked"][key] == v["tensor"], key
    assert len(marks) == len(j["locked"]) == 105
    print("Fixed study", sha(root / "survey_lock.json"))
    print(
        "Verified",
        len(r),
        "input pairs,",
        len(marks),
        "model identities,",
        len(j["local"]) + len(j["upstream"]),
        "files.",
    )


if __name__ == "__main__":
    run()
