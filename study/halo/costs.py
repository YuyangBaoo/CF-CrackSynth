"""Check the existing training-loop times and the separate inference workload.

Usage from the repository root
    python -B study/halo/costs.py /absolute/path/to/unpacked/records

No predictions, models, provider files or third-party packages are required.
These observations describe the original study runs. Loop timers exclude data
preparation and evaluation. The source inference test used generated inputs.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
from math import isfinite


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(root):
    history = root / "links"
    plan = read(history / "plan.json")
    run = read(history / "run.json")
    assert run["plan"] == sha(history / "plan.json")
    assert plan["code"] == sha(root / "link_control.py")
    assert len(run["files"]) == 120
    arms = {
        "v6_unlinked": "Insert",
        "v6": "Paired",
        "within": "Within",
        "support": "Support",
    }
    with (root / "analysis/links/model.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        key = {
            (r["source"], r["target"], int(r["seed"]), r["arm"]): r
            for r in csv.DictReader(stream)
            if r["branch"] == "A" and r["arm"] in arms
        }
    assert len(key) == 240
    data = {}
    for name, digest in sorted(run["files"].items()):
        if not name.startswith("A/"):
            continue
        path = history / name
        assert sha(path) == digest
        x = read(path)
        a, b, i = x["source"], x["target"], x["seed"]
        assert a != b and i in range(3) and name == f"A/{a}_to_{b}/{i}.json"
        assert x["plan"] == run["plan"]
        for arm in arms:
            u = x["records"][arm]["training"]
            k = a, b, i, arm
            ref = key[k]
            assert ref["bank"] == x["bank"] and ref["model"] == u["sha256"]
            assert (u["arm"], u["seed"], u["updates"], u["cap"], u["batch"]) == (
                arm,
                i,
                100,
                64,
                8,
            )
            assert all(v > 0 and isfinite(v) for v in (u["seconds"], u["peak_gib"]))
            data[k] = u["seconds"], u["peak_gib"]
    assert data.keys() == key.keys()
    print(
        "Recorded historical real-only 100-step update times. Validation, score generation and input preparation excluded."
    )
    for arm, label in arms.items():
        seconds, mem = zip(*(values for k, values in data.items() if k[-1] == arm))
        assert len(seconds) == 60
        print(
            label,
            f"n = 60, median {median(seconds):.3f} s, range {min(seconds):.3f} to {max(seconds):.3f} s, median peak {median(mem):.3f} GiB",
        )
    timing = read(root / "timing.json")
    assert timing["script"] == sha(root / "timing.py")
    print(timing["device"], timing["workload"])
    for b in (1, 8):
        xx = [
            v for v in timing["results"] if v["batch"] == b and v["method"] == "anchor"
        ]
        assert len(xx) == len({(v["source"], v["seed"]) for v in xx}) == 15
        for v in xx:
            assert (
                len(v["raw_ms"]) == 24
                and abs(median(v["raw_ms"]) - v["median_ms"]) < 1e-8
                and v["weights"] == 14328209
            )
        print(
            f"Frozen source only. Batch {b}, median across 15 per-fit medians {median(v['median_ms'] for v in xx):.4f} ms per item"
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Leave assertions enabled.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    measure(cli.parse_args().records)
