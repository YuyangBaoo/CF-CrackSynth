"""Standalone, read-only verification of the dated follow-up design. Python 3.11+."""

from pathlib import Path
from one_identity import digest, load, MODES, DOMAIN_SIZES, CODES


def verify():
    here = Path(__file__).resolve().parent
    one = here / "one_lock.json"
    plan = load(one)
    old = here.parent / "registration"
    methods = load(here / "one_states.json")
    for file, sha in plan["files"].items():
        assert Path(file).name == file and digest(here / file) == sha, file
    assert digest(here / "one_sources.json") == plan["cohort_sha256"]
    for tag, file in (
        ("registration", old / "lock.json"),
        ("evaluation", here.parent / "evaluation" / "scoring.json"),
        ("models", old / "models.json"),
    ):
        assert digest(file) == plan["prior"][tag], tag
    assert set(methods) == {f"{i}_{s}_{arm}" for i in range(5) for s in range(3) for arm in MODES}
    old_table = load(old / "models.json")["common"]
    for key, row in methods.items():
        i, s, arm = key.split("_", 2)
        assert row["seed"] == int(s) and arm == row["arm"] and row["view"] == "hybrid"
        old_run = old_table[f"{i}_{s}_union"]
        assert old_run["source"] == row["source"] and old_run["calibration"] == row["calibration"]
        for f in ("tensor", "record", "calibration"):
            assert len(bytes.fromhex(row[f])) == 32
    assert load(here / "single_decision.json")["go"] is True
    assert plan["rules"]["n"] == DOMAIN_SIZES and plan["rules"]["streams"] == CODES
    assert sum(v["n"] for v in plan["prior"]["fields"].values()) == 6703
    print("One-view follow-up", digest(one))
    print("Declared files", len(plan["files"]), "matched states", len(methods), "arms", len(MODES))
    print("Unique tensors", len({v["tensor"] for v in methods.values()}))
    return digest(one)


if __name__ == "__main__":
    verify()
