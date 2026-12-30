"""Read-only membership check. No model loading, data access or third-party packages."""

import csv, json, hashlib
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def run():
    p = Path(__file__).resolve().parent
    d = p / "label_states.json"
    assert sha(d) == "06aba75fcfec778127c8502400931066fdfa37eb2b7d34841987b34e38a7cab9"
    ids = load(d)
    for f in ["diagnose_labels.py", "label_audit.py", "label_diagnostic.py", "LABEL_TEST.md"]:
        assert ids["files"][f] == sha(p / f)
    controls = {}
    for scope, h, name, rule in [
        ("one", "one_view", "one_states.json", "one_direct"),
        ("two", "registration", "models.json", "direct"),
    ]:
        path = p.parent / h / name
        assert sha(path) == ids["files"][name]
        data = load(path) if scope == "one" else load(path)["common"]
        for i in range(5):
            for j in range(3):
                prefix = f"{i}_{j}_"
                start = data[prefix + rule]
                for kind in ("native", "random", "shift", "complete"):
                    k = prefix + scope + "_" + kind
                    row = ids["states"][k]
                    assert (
                        row["arm"] == k[4:]
                        and row["source"] == start["source"]
                        and row["seed"] == j
                    )
                    assert (
                        row["control"] == start["record"]
                        and row["view"] == start["view"] == "hybrid"
                    )
                    assert (
                        row["calibration"] == start["calibration"]
                        and len(bytes.fromhex(row["tensor"])) == 32
                    )
                    controls[k] = row["record"]
    assert len(controls) == len(ids["states"]) == len(set(controls.values())) == 120
    with (p / "historical_effects.csv").open() as h:
        hist = list(csv.DictReader(h))
    assert len(hist) == 60 and all(
        int(v["wins"]) == 19
        for v in hist
        if v["target"] == "all" and v["right"] in ("random", "shift")
    )
    print("Checked 120 supervised diagnostics, 30 control links and 60 historical summaries.")


if __name__ == "__main__":
    run()
