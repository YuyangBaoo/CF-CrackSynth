"""Reconstruct the exact calls for the concrete photographs fixed by one_support.py.
Feed the unchanged selected.json and evidence.json after running the separate decision.
No search for better or clearer examples. Counts on the displayed masks omit the cut level.
"""

from pathlib import Path
import sys, numpy as np
from one_identity import digest, load, save
from field_engine import checked, inputs
from field_stats import arrayhash
import one_score


def trace(design, roster, selection, identity, out, home="new_panels", scores="testing_one"):
    import anchors, generalize, paired_changes, pilot

    anchors.setup(0)
    plan = checked("one_lock.json", design)
    reg = checked(Path(home) / "roster.json", roster)
    assert reg["planned"] == design
    info = load(identity)
    assert info["plan"] == design and info["roster"] == roster
    lock = checked("lock.json", plan["prior"]["registration"])
    record = checked("scoring.json", plan["prior"]["evaluation"])
    assert digest("one_states.json") == plan["files"]["one_states.json"]
    group = "concrete"
    base, xx = inputs(home, group, reg["test"][group])
    manifest = load(base / "manifest.json")
    full = np.load(base / "native_y.npy", mmap_mode="r")
    grid = np.concatenate(
        [paired_changes.from_uint(xx[j : j + 128], "hybrid", True) for j in range(0, len(xx), 128)]
    )
    cases = load(selection)[group]
    directory = Path(out)
    directory.mkdir(exist_ok=False)
    runs = {
        k: (p, v)
        for k, p, v in one_score.inventory(
            "single", record, lock, group, ["one_conf", "one_direct"]
        )
    }
    result = {}
    for sign in ("gain", "loss"):
        case = cases[sign]["case"]
        if case is None:
            continue
        uid = case["uid"]
        j = manifest["ids"].index(uid)
        y = full[j]
        assert y.shape == (512, 512) and y.sum() == case["positive"] > 0
        rows = {}
        arrays = {}
        for label, name in (("method", "one_conf"), ("control", "one_direct")):
            key = case[label]
            assert key == f"{case['source_index']}_{case['seed']}_{name}"
            folder, spec = runs[key]
            f = Path(scores) / "single" / group / (key + ".json")
            report = load(f)
            assert (
                report["model"]["tensor"] == spec["tensor"] and report["model"]["locked"] == roster
            )
            assert digest(f.with_suffix(".npz")) == report["rows_sha256"]
            net = generalize.load_state(dict(state=spec["tensor"]), folder)
            assert anchors.state_hash(net) == spec["tensor"]
            raw = pilot.predict(net, grid, False)
            assert arrayhash(raw) == report["model"]["logits"]
            v = raw[j].copy()
            arrays[name] = v
            cut = report["cuts"]["0.01"]
            scores_full = v.repeat(2, 0).repeat(2, 1)
            mask = scores_full > cut["logit"]
            at = scores_full == cut["logit"]
            whole_tp = int((mask & y).sum())
            whole_fp = int((mask & ~y).sum())
            tie_tp = int((at & y).sum())
            tie_fp = int((at & ~y).sum())
            with np.load(f.with_suffix(".npz"), allow_pickle=False) as d:
                for k, r in dict(
                    whole_tp=whole_tp, whole_fp=whole_fp, tie_tp=tie_tp, tie_fp=tie_fp
                ).items():
                    assert int(d[k][j]) == r
            assert abs((whole_tp + cut["alpha"] * tie_tp) - case[label + "_tp"]) < 1e-6
            assert abs((whole_fp + cut["alpha"] * tie_fp) - case[label + "_fp"]) < 1e-6
            rows[name] = dict(
                run=key,
                source=spec["source"],
                seed=spec["seed"],
                sha=digest(f),
                tensor=spec["tensor"],
                panel=report["model"]["logits"],
                image=arrayhash(v),
                cut=cut["logit"],
                alpha=cut["alpha"],
                tp=whole_tp,
                fp=whole_fp,
                tied_tp=tie_tp,
                tied_fp=tie_fp,
            )
            del raw, net
        f = directory / (sign + ".npz")
        with f.open("xb") as h:
            np.savez_compressed(h, **arrays)
        result[sign] = dict(n=cases[sign]["n"], case=case, counts=rows, arrays=digest(f))
        print(
            sign,
            uid,
            [(k, r["tp"], r["fp"], r["tied_tp"], r["tied_fp"]) for k, r in rows.items()],
            flush=True,
        )
    save(
        directory / "cases.json",
        dict(plan=design, roster=roster, selection=digest(selection), results=result),
    )


if __name__ == "__main__":
    trace(*sys.argv[1:])
