"""Check the public decisions and replay measurements without images or model files."""
from pathlib import Path
import argparse
import json
import statistics as st
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "carrier_tests"))
from offline_tools import setup, verify, unpack, tables, records, sha, same, number

setup(HERE)
H = "cff9a19e9aff3c7f449d4e880817318c23b7d6e7fa6ef140d2a58cae0093882e"
CHECKED = HERE / "checked"
BEFORE = HERE.parent / "audit_decisions"
PAIRS = {
    "direct": ("union", "direct"),
    "shuffle": ("union", "union_shuffle"),
    "hard": ("union", "H"),
    "confidence": ("union", "union_self"),
    "single": ("one_conf", "one_direct"),
    "replacement": ("one_conf", "union"),
}

def load(path):
    return json.loads(path.read_text(encoding="utf-8"))

def compare_fields(name, reference, mode, n):
    rows = records(CHECKED / (name + ".csv"))
    initial = records(BEFORE / (name + ".csv"))
    assert len(rows) == len(initial) == n
    matched = set()
    for a, b in zip(initial, rows, strict=True):
        assert all(a[k] == b[k] for k in a), (a, b)
        d, m, test = (a[k] for k in ("panel", "match", "test"))
        assert (d, m, test) not in matched
        matched.add((d, m, test))
        x, y = [reference[mode][d][m + "_" + k] for k in PAIRS[test]]
        assert x["N"] == y["N"] and x["P"] == y["P"] == int(b["positives"])
        assert x["N"] + x["P"] == int(b["valid"])
        rx, ry = [100 * obj["cuts"]["0.01"]["r"] for obj in (x, y)]
        for k, value in (("r_first", rx), ("r_second", ry), ("delta", rx - ry)):
            number(b[k], value)
        number(b["pixels_pct"], 100 * int(a["queried"]) / int(a["valid"]))
        lo, hi = float(a["lo"]), float(a["hi"])
        decision = int(lo > 0) - int(hi < 0)
        assert lo <= rx - ry <= hi and b["covered"] == "1"
        assert int(a["decision"]) == decision
        assert not decision or decision * (rx - ry) > 0
        if mode == "inspect":
            ux, uy = [reference["later"][d][m + "_" + k] for k in PAIRS[test]]
            number(b["next_pp"], 100 * (ux["cuts"]["0.01"]["r"] - uy["cuts"]["0.01"]["r"]))
    return rows

def quick():
    verify(HERE, HERE / "SHA256SUMS")
    verify(BEFORE, BEFORE / "SHA256SUMS")
    for folder in (CHECKED, BEFORE):
        assert sha(folder / "receipts.json") == H
    ref = load(CHECKED / "reference.json")
    rows = compare_fields("full", ref, "all", 180)
    inspect = compare_fields("inspect", ref, "inspect", 30)
    assert sum(int(r["decision"]) * float(r["next_pp"]) < 0 for r in inspect) == 1
    assert sum(int(r["decision"]) != 0 for r in rows) == 178
    assert all(r["plug_in"] == r["reference"] for r in rows)
    visits = records(HERE / "windows.csv")
    assert len(visits) == 90
    for panel, n, wins, flips in (("tunnel", 292, 13, 0), ("sz", 1407, 4, 7)):
        selected = [r for r in rows if r["panel"] == panel and r["test"] == "direct"]
        assert len(selected) == 15 and all(int(r["photos"]) == n for r in selected)
        assert all(int(r["decision"]) != 0 and float(r["pixels_pct"]) <= 5 for r in selected)
        assert sum(r["decision"] == "1" for r in selected) == wins
        sign = {r["match"]: int(r["decision"]) for r in selected}
        window = [r for r in visits if r["panel"] == panel and r["allowance"] == "5"]
        assert len(window) == 15 and all(int(r["direct_empty"]) == int(r["paired_empty"]) == 5*n for r in window)
        mismatch = sum(int(r["gain"]) * sign[r["match"]] < 0 for r in window)
        assert mismatch == flips, (panel, mismatch)
        area = st.median(float(r["pixels_pct"]) for r in selected)
        delta = st.mean(float(r["delta"]) for r in selected)
        print(f"{panel}: gains {wins}/15, mean {delta:+.3f} pp, median area {area:.3f}%, window reversals {mismatch}")
    protected = records(HERE / "cutoff_diagnostic.csv")
    assert len(protected) == 120 and all(int(r["exceeded"]) == (r["rule"] == "estimate") for r in protected)
    extra = records(HERE / "umit_diagnostic.csv")
    assert len(extra) == 120 and all(r["covered"] == "1" and r["wrong"] == "0" for r in extra)
    assert sum(int(r["decision"]) != 0 for r in extra) == 118
    print("All 210 earlier rows agree. For 180 full-survey comparisons, 178 declarations and 2 deferrals.")
    print("The point estimator also got all 180 directions right.")

def replay(directory, root):
    assets = verify(directory, HERE / "SCORE_ASSETS.sha256")
    for file in assets:
        unpack(Path(directory) / file, root)
    import survey_report, survey_cut, audit_details
    import window_visits, threshold_check, audit_strong
    checked = root / "replay"
    detail = root / "scores"
    truth, part = root / "unmasked", root / "sealed"
    survey_report.report(part, checked, truth)
    assert sha(checked / "receipts.json") == H
    same(load(checked / "reference.json"), load(CHECKED / "reference.json"))
    for f in sorted(CHECKED.glob("*.csv")):
        tables(f, checked / f.name)
    survey_cut.summarize(part, root / "cutoffs", checked / "reference.json", root / "policy_replay.csv")
    tables(HERE / "policies.csv", root / "policy_replay.csv")
    audit_details.run(checked / "full.csv", detail, truth, truth)
    for f in sorted((HERE / "all_scores").glob("*.csv")):
        tables(f, detail / f.name)
    window_visits.summarize(root / "windows", "tunnel,sz", root / "window_replay.csv")
    tables(HERE / "windows.csv", root / "window_replay.csv")
    threshold_check.report(root / "op_study", root, checked / "reference.json", root / "cutoff_replay.csv")
    tables(HERE / "cutoff_diagnostic.csv", root / "cutoff_replay.csv")
    audit_strong.replay(root / "um_follow", truth, part, root / "umit_replay.csv")
    tables(HERE / "umit_diagnostic.csv", root / "umit_replay.csv")
    print("Replayed all six archives.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, help="folder containing all six release archives")
    args = parser.parse_args()
    quick()
    if args.assets:
        with tempfile.TemporaryDirectory(prefix="verify_fixed_") as tmp:
            replay(args.assets, Path(tmp))
