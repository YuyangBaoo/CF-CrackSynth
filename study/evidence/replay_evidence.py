"""Numerical replay of the transfer, diagnostic and external score tables."""
from pathlib import Path
import argparse, contextlib, hashlib, io, json, os, shutil, statistics, sys, tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "carrier_tests"))
from offline_tools import setup, records, number, same, tables, sha, verify, unpack
setup(HERE)
DETAIL = HERE / "details"
ASSETS = HERE / "SCORE_ASSETS.sha256"

def obj(p):
    return json.loads(Path(p).read_bytes())

def quick():
    verify(HERE, HERE / "SHA256SUMS")
    index = obj(HERE / "transfers" / "index.json")
    assert index["n"] == 5520 and index["methods"] == 92 and index["pairs"] == 222
    estimates = {r["method"]: r for r in records(HERE / "transfers/estimates.csv") if r["scope"] == "all"}
    assert len(estimates) == 92
    total = 0
    for path in sorted((HERE / "raw").iterdir()):
        design = obj(path / "design.json")
        assert sha(path / "runs.csv") == design["runs"]
        trials = records(path / "runs.csv")
        assert len(trials) == design["n"] == len(design["arms"]) * 60
        total += len(trials)
        for arm in design["arms"]:
            r = [z for z in trials if z["arm"] == arm]
            assert len({(v["source"], v["target"], v["seed"]) for v in r}) == 60
            mean = statistics.mean(float(t["r1"]) for t in r)
            number(mean, estimates[path.name + "/" + arm]["r1"])
    assert total == 5520
    regions = {}
    pairs = records(HERE / "regions/runs.csv")
    assert len(pairs) == 7920
    for r in pairs:
        key = tuple(r[k] for k in ["direction", "seed", "group", "ceiling"])
        actual = int(r["false"])
        assert actual == regions.setdefault(key, actual)
        assert actual <= int(r["ceiling"]) * int(r["images"])
    for name, table, n in [("field", "estimates", 1204), ("follow", "means", 902)]:
        runs = records(HERE / name / "runs.csv")
        summary = records(HERE / name / (table + ".csv"))
        assert len(runs) == n
        for row in summary:
            fit = [r for r in runs if all(row[k] == r[k] for k in ("dataset", "scope", "arm"))]
            assert len(fit) == int(row["fits"])
            for col in ("r1", "p1", "ap16", "op_fpr"):
                number(row[col], statistics.mean(float(r[col]) for r in fit))
        print(name, n, "scores,", len(summary), "means")
    decision = obj(HERE / "follow/decision.json")
    assert not decision["pass_both_lower_limits"] and not decision["reaches_size"]
    assert obj(DETAIL / "resources.json")["targets_met"]
    assert obj(DETAIL / "carrier.json")["correspondence"]["pairs"] == 12000
    print("5,520 transfer records, 92 family entries and 7,920 region rows checked.")

def stage(root):
    base = HERE.parent
    for sub, files in {
        "registration": "lock.json models.json field_stats.py area_rank.py",
        "evaluation": "scoring.json access.json",
        "one_view": "one_lock.json one_states.json one_identity.py one_result.py field_values.py",
        "follow_checks": "label_states.json diagnose_labels.py LABEL_TEST.md label_audit.py label_diagnostic.py area_budget.py"
    }.items():
        for n in files.split():
            shutil.copyfile(base / sub / n, root / n)

def compare_files(folder, name):
    expected = HERE / name
    for f in sorted(expected.glob("*")):
        if f.suffix == ".csv":
            tables(f, folder / f.name)
        elif f.name == "evidence.json":
            a, b = obj(f), obj(folder / f.name)
            # CSV digests can vary by the last bit across platforms.
            assert a.keys() == b.keys()
            for k in set(a) - {"files"}:
                same(a[k], b[k])
        elif f.name in ("report.json", "verification.json", "index.json"):
            a, b = obj(f), obj(folder / f.name)
            assert a.keys() == b.keys()
            for k in set(a) - {"hashes", "estimates", "records", "digests", "origins"}:
                same(a[k], b[k])
        else:
            same(obj(f), obj(folder / f.name))

def transfers(root, assets):
    import paired_history, compare_history, score_queues
    for name in ("transfer_scores.zip", "queues15.zip"):
        unpack(assets / name, root, ("zip", "npz"))
    children = verify(root, HERE / "TRANSFERS.sha256")
    assert len(children) == 10
    for name in children:
        unpack(root / name, root)
        folder = name.removesuffix("_run.zip")
        spec = obj(HERE / "raw" / folder / "design.json")
        dest = root / "summaries" / folder
        with contextlib.redirect_stdout(io.StringIO()):
            paired_history.audit(root / folder, dest, spec["arms"], spec["directions"])
        assert sha(dest / "draws.npy") == spec["draws"]
        tables(HERE / "raw" / folder / "runs.csv", dest / "runs.csv")
        print(folder, "draws and scores agree", flush=True)
    compare_history.report(root / "summaries", root / "transfers")
    compare_files(root / "transfers", "transfers")
    with contextlib.chdir(HERE):
        score_queues.run(root / "common_region", root / "regions", root / "past_common/scored")
    compare_files(root / "regions", "regions")

def resources(root):
    metrics = obj(DETAIL / "resources.json")
    assert metrics["matched"] == 15
    runs = []
    for i in range(5):
        for j in range(3):
            sample = obj(root / "speed" / f"{i}_{j}.json")
            runs.append({x["arm"]: x for x in sample})
    for k, results in metrics["benchmarks"].items():
        ratios = [r["one_conf"][k] / r["union"][k] for r in runs]
        same(results["matched_ratios"], ratios)
        number(results["median_ratio"], statistics.median(ratios))
        same(results["range"], [min(ratios), max(ratios)])
        for arm, value in results["medians"].items():
            number(value, statistics.median(r[arm][k] for r in runs))
    assert metrics["targets_met"] == all(metrics["benchmarks"][k]["median_ratio"] <= .8 for k in ("total_seconds", "peak_bytes"))
    print("Resource measurements agree.")

def surveys(root, assets):
    import field_values, summary_checks, group_summary, teacher_field
    import exact_cost, retro_one, latent_summary, window_visits, audit_budget
    import one_result, diagnose_labels, read_resolution
    for f in ("survey_scores.zip", "later_scores.zip", "reptiming16.zip"):
        unpack(assets / f, root)
    resources(root)
    trial, later = root / "trial", root / "testing_one"
    stage(root)
    assert sha(root / "field_values.py") == sha(Path(field_values.__file__))
    with contextlib.chdir(root):
        field_values.run(trial, root, root / "panels", root / "field", "extended")
        compare_files(root / "field", "field")
        summary_checks.report(root / "checks", trial, root, root / "sensitivity")
        summary_checks.cameras(root / "checks", trial, root, root / "sensitivity", ["common", "strong", "adapt"])
        compare_files(root / "sensitivity", "checks")
        group_summary.get(trial, root / "blocks", root / "grouped")
        compare_files(root / "grouped", "groups")
        shutil.copytree(root / "teacher_repeat/uk", root / "teacher_evaluation/uk")
        teacher_field.summarize(root / "teacher_evaluation")
        tables(DETAIL / "teacher.csv", root / "teacher_evaluation/totals.csv")
        same(obj(DETAIL / "teacher_uncertainty.json"), obj(root / "teacher_evaluation/uncertainty.json"))
        exact_cost.reports(root / "order_costs", root / "cost.json")
        same(obj(DETAIL / "cost.json"), obj(root / "cost.json"))
        latent_summary.run(assets / "occupancy_set.zip", root / "carrier.json")
        same(obj(DETAIL / "carrier.json"), obj(root / "carrier.json"))
        retro_one.run(later, trial, root / "earlier")
        compare_files(root / "earlier", "earlier")
        window_visits.summarize(root / "visit_prior", "uk,concrete", root / "window.csv")
        tables(DETAIL / "earlier_windows.csv", root / "window.csv")
        for dest, panels in [("area_early", "uk,bridge"), ("area_late", "concrete")]:
            audit_budget.process(root / "operate", trial, later, root / dest, panels)
            compare_files(root / dest, dest)
        panels = root / "new_panels"
        for name in ["roster.json", "concrete/encoding.json"]:
            shutil.copyfile(HERE.parent / "follow_inputs" / name, panels / name)
        design, roster = sha(root / "one_lock.json"), sha(panels / "roster.json")
        one_result.run(later, panels, root / "follow", "complete", design, roster)
        compare_files(root / "follow", "follow")
        read_resolution.run(root / "resolution", later, panels, root / "grid", design, roster)
        compare_files(root / "grid", "resolution")
        diagnose_labels.audit(sha(root / "label_states.json"), roster, panels,
                              root / "testing_labels", later, root / "omissions")
        compare_files(root / "omissions", "omissions")
    print("Field and follow-up estimates agree.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--stage", choices=["transfers", "surveys", "both"], default="both")
    args = parser.parse_args()
    quick()
    if args.assets:
        files = args.assets.resolve()
        verify(files, ASSETS)
        with tempfile.TemporaryDirectory(prefix="crack_tables_") as folder:
            if args.stage in ("transfers", "both"):
                transfers(Path(folder), files)
            if args.stage in ("surveys", "both"):
                surveys(Path(folder), files)
