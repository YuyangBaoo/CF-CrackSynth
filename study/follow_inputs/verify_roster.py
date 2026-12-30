"""Pure standard library check of enrollment, registered cohort and reference accounting.
It validates the archived decisions and summaries. To repeat image screening use one_reader.py with the previous image index.
"""

import csv, hashlib, json, re
from pathlib import Path
from datetime import datetime, timezone


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify():
    here = Path(__file__).resolve().parent
    reg = here.parent / "one_view"
    before = reg / "one_lock.json"
    label = "c12b762b4c357a3e3fa8ceb68eeb7e24ad352a458c7f2f38a9bdb28adb522993"
    assert sha(before) == label
    design = load(before)
    inputs = here / "one_roster.csv"
    selected = here / "eligibility.csv"
    recorded = load(here / "roster.json")
    assert recorded["indexes"] == 8987 + 6575 + 128
    assert recorded["planned"] == label and recorded["roster"] == sha(inputs)
    assert recorded["eligibility"] == sha(selected)
    files = reg / "one_sources.json"
    assert sha(files) == design["cohort_sha256"]
    groups = ["concrete", "distress"]
    assert design["rules"]["n"] == dict(concrete=379, distress=231)
    rows = read(inputs)
    decisions = read(selected)
    assert [(r["collection"], r["uid"]) for r in rows] == [
        (r["collection"], r["id"]) for r in decisions
    ]
    assert [r["collection"] for r in rows] == [
        g for g in groups for _ in range(design["rules"]["n"][g])
    ]
    seen = set()
    for group in groups:
        home = here / group
        specs = [r for r in load(files) if r["collection"] == group]
        [spec] = specs
        t = recorded["test"][group]
        acquired = [
            json.loads(r) for r in (home / "receipt.jsonl").read_text(encoding="utf8").splitlines()
        ]
        completed = [row for row in acquired if row[1] == "ok"]
        [record] = completed
        assert record[2] == spec["name"] and record[3]["bytes"] == spec["bytes"]
        assert record[3]["sha256"] == recorded["archives"][group]
        assert (
            datetime.fromisoformat(record[3]["end"])
            >= datetime.fromisoformat(record[3]["start"])
            > datetime(2026, 12, 30, 12, 22, 30, tzinfo=timezone.utc)
        )
        raw = [r for r in rows if r["collection"] == group]
        ids = [r["uid"] for r in raw]
        assert ids == sorted(set(ids))
        if group == "concrete":
            assert ids == [f"image_{i:03}" for i in range(1, 380)]
        assert len({r[x] for r in raw for x in ("image", "mask")}) == len(ids) * 2
        tab = load(home / "manifest.json")
        assert tab["collection"] == group and t["n"] == tab["n"] == len(tab["ids"]) == len(
            tab["rows"]
        )
        assert (
            sha(home / "manifest.json") == t["manifest"]
            and sha(home / "encoding.json") == t["encoding"]
        )
        accepted = []
        hashes = []
        for r in decisions:
            if r["collection"] != group:
                continue
            assert all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("closest", "pixels"))
            assert -1.00001 <= float(r["max_cosine"]) <= 1.00001
            reason = (
                "equal"
                if r["same_as"]
                else ("similar" if float(r["max_cosine"]) > 0.995 else "retained")
            )
            assert reason == r["status"]
            if reason == "retained":
                assert r["pixels"] not in seen
                seen.add(r["pixels"])
                accepted.append(r["id"])
                hashes.append(r["pixels"])
        assert accepted == tab["ids"] == [r["id"] for r in tab["rows"]]
        assert hashes == [r["digest"] for r in tab["rows"]]
        ref = load(home / "encoding.json")
        assert accepted == [r[0] for r in ref["rows"]]
        assert (
            len(ref["counts"]) == 256
            and sum(ref["counts"]) == sum(r[2] for r in ref["rows"]) == t["native_pixels"]
        )
        for meta, (uid, q, n, rule) in zip(tab["rows"], ref["rows"], strict=True):
            h, w = meta["size"]
            assert 0 <= q <= n == h * w and meta["id"] == uid and rule in ref["rules"]
        assert t["pixels"] == sum(r[1] for r in ref["rows"])
        assert sum(r[1] > 0 for r in ref["rows"]) == t["positive"] == t["n"] - t["negative"]
        print(
            group,
            len(ids),
            len(accepted),
            t["positive"],
            t["negative"],
            t["pixels"],
            t["native_pixels"],
        )
    print("roster", sha(here / "roster.json"))


if __name__ == "__main__":
    verify()
