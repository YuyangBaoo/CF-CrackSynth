"""Check the current control comparisons. The short path needs no network or Torch."""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from contrast_check import rows
from count_signs import summarize
from pixel_example import audit
from test_sweep import test

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
DATA = HERE / "results"


def equal(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            equal(x[k], y[k])
    elif isinstance(x, list):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            equal(a, b)
    elif isinstance(x, str):
        if x != y:
            equal(float(x), float(y))
    elif isinstance(x, int):
        assert x == y
    else:
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10)


def check_inputs():
    for line in (HERE / "SHA256SUMS").read_text("utf8").splitlines():
        h, name = line.split("  ")
        path = HERE / name
        assert path.resolve().is_relative_to(HERE)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == h, name
    for name in (
        "matched",
        "earlier",
        "paired_checks",
        "settings",
        "repeat_checks",
        "allowance",
        "probe_states",
        "gradients",
    ):
        assert (DATA / (name + ".csv")).is_file()


def frozen():
    actual = summarize(rows(DATA / "probe_states.csv"), rows(DATA / "gradients.csv"), STUDY)
    equal(actual, json.loads((DATA / "probe_report.json").read_bytes()))
    assert actual["after_all_crack"]["sites"] == 1848262
    assert actual["after_all_crack"]["change_any"]["count"] == 153638
    assert actual["after_all_crack"]["pair_both_down"]["count"] == 992466
    assert actual["after_all_crack"]["change_both"]["count"] == 95050
    assert actual["after_all_crack"]["score_split"]["count"] == 109503
    assert actual["after_all_crack"]["score_ties"]["count"] == 0
    equal(
        audit(STUDY / "plates/data/carrier_maps.npz"),
        json.loads((DATA / "pixel.json").read_bytes()),
    )
    models = json.loads((STUDY / "registration/models.json").read_bytes())["common"]
    for v in rows(DATA / "probe_states.csv"):
        key = v["key"] if v["phase"] == "after" else v["key"].replace("_union", "_source")
        assert v["state"] == models[key]["tensor"]
    print("Verified fixed-output results, both states per start and six descent directions")


def overview():
    allmatches = rows(DATA / "matched.csv")
    assert len(allmatches) == 90
    first = ["bridge", "uk", "tunnel", "sz", "concrete", "distress"]
    for k, wins in zip(first, [(4, 3, 0), (10, 3, 0), (13, 0, 0), (4, 4, 0), (4, 9, 1), (9, 7, 2)]):
        chosen = [t for t in allmatches if t["dataset"] == k]
        assert len(chosen) == len(set((v["source"], v["seed"]) for v in chosen)) == 15
        p, d, c = np.array([[float(t[q]) for t in chosen] for q in "PDC"])
        assert ((p > d).sum(), (p > c).sum(), ((p > d) & (p > c)).sum()) == wins
    selected = [v for v in allmatches if v["dataset"] in first[:2]]
    boot = json.loads((DATA / "photographs.json").read_bytes())
    assert sum(boot["frequency"]) == 10000 and boot["frequency"][0] == 4949
    assert boot["middle_95"] == [0, 2]
    for k in ["PD", "PS", "PC", "CD"]:
        mean = np.mean([float(t[k]) for t in selected])
        equal(float(mean), boot[k]["point"])
        if k != "CD":
            lo, hi = boot[k]["sources_and_seeds"]
            assert lo < 0 < hi
    checks = rows(DATA / "paired_checks.csv")
    intervals = rows(DATA / "allowance.csv")
    assert len(intervals) == len(checks) == 30
    for x, y in zip(intervals, checks):
        assert (x["panel"], x["match"]) == (y["panel"], y["match"])
        assert int(y["both_test"]) == -1 and float(y["upper_margin"]) < 0
        assert int(x["lo"]) <= int(x["negatives"]) <= int(x["hi"])
        assert float(y["area_bound_pct"]) < 2.66
        equal(float(x["joint_one_pp"]), float(y["actual_margin"]))
        assert float(x["joint_sup_pp"]) >= float(x["joint_one_pp"]) - 1.0e-9
        assert int(x["excluded"]) == (float(x["restricted_upper_hits"]) < 0)
        assert int(x["excluded"]) == (float(x["joint_sup_pp"]) < 0)
    assert sum(int(t["excluded"]) for t in intervals) == 27
    assert sum(int(t["full_intervals"]) for t in intervals) == 8771826
    assert sum(float(t["joint_half_pp"]) > 0 for t in intervals) == 2
    assert round(max(float(t["joint_sup_pp"]) for t in intervals), 3) == 0.518
    assert len(rows(DATA / "repeat_checks.csv")) == 8
    print("Verified six sets of matched starts and all 30 interval summaries")


def replay(archives):
    with tempfile.TemporaryDirectory() as folder:
        dest = Path(folder)
        scripts = ["contrast_check"]
        if archives:
            scripts.extend(["resample_controls", "allowance_sweep"])
        for name in scripts:
            cmd = [sys.executable, "-B", str(HERE / (name + ".py")), "--out", str(dest)]
            if archives:
                cmd.extend(["--archives", str(archives)])
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        files = sorted(dest.glob("*"))
        assert len(files) == (7 if archives else 4)
        for f in files:
            other = DATA / f.name
            if f.suffix == ".json":
                equal(json.loads(f.read_bytes()), json.loads(other.read_bytes()))
            else:
                equal(rows(f), rows(other))
            print("Regenerated", f.name)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--archives", type=Path, help="directory with survey_scores.zip and restricted15.zip"
    )
    args = ap.parse_args()
    check_inputs()
    frozen()
    overview()
    test()
    replay(args.archives)
    print("Control checks passed")
