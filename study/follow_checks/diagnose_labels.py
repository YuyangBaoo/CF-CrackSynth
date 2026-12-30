"""Additional check on already trained TUT label interventions. Read LABEL_TEST.md.
These supervised controls have a separate score directory and are never candidates.
"""

from pathlib import Path
import sys, tempfile, concurrent.futures as cf, multiprocessing as mp
import numpy as np
from one_identity import digest, load, save, CODES
from one_result import load_arm, savecsv
import field_values as fv

RULES = ("native", "random", "shift", "complete")
FILES = [
    "diagnose_labels.py",
    "LABEL_TEST.md",
    "label_audit.py",
    "label_diagnostic.py",
    "one_lock.json",
    "one_states.json",
    "models.json",
    "scoring.json",
    "field_stats.py",
    "area_rank.py",
    "field_values.py",
    "one_result.py",
    "one_identity.py",
]


def identity(base):
    import label_audit

    rows, _ = label_audit.training(base)
    assert len(rows) == 120
    plan = load("one_lock.json")
    assert digest("one_states.json") == plan["files"]["one_states.json"]
    assert digest("models.json") == plan["prior"]["models"]
    assert digest("scoring.json") == plan["prior"]["evaluation"]
    controls = {"one_direct": load("one_states.json"), "direct": load("models.json")["common"]}
    states = {}
    for row in rows:
        prefix = str(row["source"]) + "_" + str(row["seed"]) + "_"
        arm = row["stream"] + "_" + row["assignment"]
        k = prefix + arm
        f = Path(base) / "labels" / "fit" / (k + ".json")
        r = load(f)
        state = row["diagnostic"]
        a = "one_direct" if row["stream"] == "one" else "direct"
        scope = "single" if a == "one_direct" else "common"
        h = Path(base) / scope / "fit" / (prefix + a + ".json")
        matched = controls[a][prefix + a]
        assert digest(h) == matched["record"] and matched["tensor"] == load(h)["state"]
        assert r["arm"] == arm and r["state"] == state
        states[k] = dict(
            source=r["source"],
            seed=r["seed"],
            tensor=state,
            arm=arm,
            view=r["view"],
            record=digest(f),
            cut=r["source_val"]["threshold"],
            calibration=r["source_val"]["uid_digest"],
            control=matched["record"],
        )
    assert len(states) == 120
    register = dict(files={f: digest(f) for f in FILES}, states=states)
    return register


def bind(base, target):
    save(target, identity(base))
    print(digest(target))


def check(locked, roster, panels):
    f = "label_states.json"
    assert digest(f) == locked
    reg = load(f)
    assert reg["files"] == {f: digest(f) for f in FILES}
    meta = Path(panels) / "roster.json"
    assert digest(meta) == roster
    sample = load(meta)
    plan = load("one_lock.json")
    assert sample["planned"] == digest("one_lock.json")
    assert plan["rules"]["streams"] == CODES and plan["rules"]["draws"] == 10000
    return reg, sample, plan


def infer(locked, roster, panels="new_panels", out="testing_labels", nproc="3"):
    from field_stats import process, arrayhash
    from field_engine import inputs, collect
    import anchors, pilot, paired_changes, generalize

    reg, sample, plan = check(locked, roster, panels)
    assert identity(".") == reg
    nproc = int(nproc)
    assert 1 <= nproc <= 5
    anchors.setup(0)
    with (
        tempfile.TemporaryDirectory(dir="/dev/shm", prefix="labelscore-") as temp,
        cf.ProcessPoolExecutor(nproc, mp_context=mp.get_context("spawn")) as pool,
    ):
        for g in CODES:
            root, xx = inputs(panels, g, sample["test"][g])
            grid = np.concatenate(
                [
                    paired_changes.from_uint(xx[i : i + 128], "hybrid", True)
                    for i in range(0, len(xx), 128)
                ]
            )
            parent = Path(out) / "labels" / g
            parent.mkdir(parents=True, exist_ok=True)
            tasks = []
            for k, v in sorted(reg["states"].items()):
                dest = parent / (k + ".json")
                m = dict(**v, scope="labels", collection=g, locked=roster, membership=locked)
                if dest.exists():
                    d = load(dest)
                    assert d["identity"] == sample["test"][g]["manifest"]
                    assert all(d["model"][f] == x for f, x in m.items())
                    assert digest(dest.with_suffix(".npz")) == d["rows_sha256"]
                    continue
                while len(tasks) >= nproc + 1:
                    collect(tasks)
                net = generalize.load_state(dict(state=v["tensor"]), Path("labels/weights"))
                assert anchors.state_hash(net) == v["tensor"]
                raw = pilot.predict(net, grid, False)
                assert raw.shape == (len(xx), 256, 256)
                m["logits"] = arrayhash(raw)
                pf = Path(temp) / (k + ".npy")
                with pf.open("xb") as f:
                    np.save(f, raw, allow_pickle=False)
                del raw, net
                tasks.append((pool.submit(process, pf, root, dest, m, 10000, CODES[g]), pf))
                print(g, k, flush=True)
            collect(tasks, True)
            assert not tasks
            del grid, xx


def summary(g, name, contrast, z):
    assert z.shape == (15, 10001)
    q = z.reshape(5, 3, -1)
    u = q.mean((0, 1))
    a = u[1:][np.isfinite(u[1:])]
    if len(a) < 9500:
        raise ValueError("too few draws")
    lo, hi = np.quantile(a, [0.025, 0.975], method="linear")
    result = dict(
        collection=g,
        edits=name,
        contrast=contrast,
        estimate=u[0],
        low=lo,
        high=hi,
        draws=len(a),
        positive=int((z[:, 0] > 0).sum()),
    )
    for k, v in enumerate(q[:, :, 0].mean(1)):
        result["source_" + str(k)] = v
    for k, v in enumerate(q[:, :, 0].mean(0)):
        result["schedule_" + str(k)] = v
    return result


def audit(locked, roster, panels, scores, directs, out):
    reg, sample, plan = check(locked, roster, panels)
    fv.SEED.update(CODES)
    fv.MAIN = (*fv.MAIN, *CODES)
    controls = {"single": load("one_states.json"), "common": load("models.json")["common"]}
    levels = []
    changes = []
    fingerprints = {}
    results = []
    for g in CODES:
        meta = load(Path(panels) / g / "manifest.json")
        assert digest(Path(panels) / g / "manifest.json") == sample["test"][g]["manifest"]
        assert meta["ids"] == meta["groups"] == sorted(set(meta["ids"]))
        stack = []
        for stream, scope, control in [
            ("one", "single", "one_direct"),
            ("two", "common", "direct"),
        ]:
            z = {}
            for rule in ("direct", *RULES):
                arm = stream + "_" + rule
                other = rule == "direct"
                selected = scope + "/" + control if other else "labels/" + arm
                loc = Path(directs if other else scores)
                catalog = controls[scope] if other else reg["states"]
                a = load_arm(loc, g, selected, catalog, sample, plan, roster, fingerprints)
                z[rule] = a.boot
                results.extend(a.rows)
                levels.append(summary(g, stream, rule, a.boot))
            for m, n in [
                ("native", "direct"),
                ("native", "random"),
                ("native", "shift"),
                ("complete", "direct"),
                ("complete", "native"),
            ]:
                changes.append(summary(g, stream, m + " - " + n, z[m] - z[n]))
            diff = z["native"] - (z["random"] + z["shift"]) * 0.5
            changes.append(summary(g, stream, "native - mean controls", diff))
            stack.append(diff)
        row = summary(g, "both", "native - mean controls", np.mean(stack, axis=0))
        changes.append(row)
        print(g, *(round(row[k] * 100, 4) for k in ("estimate", "low", "high")))
    assert len(results) == 300
    target = Path(out)
    target.mkdir(exist_ok=False)
    for name, values in [("runs", results), ("means", levels), ("effects", changes)]:
        savecsv(target / (name + ".csv"), values)
    save(
        target / "report.json",
        dict(
            roster=roster,
            membership=locked,
            panels=fingerprints,
            hashes={p.name: digest(p) for p in target.glob("*.csv")},
        ),
    )


if __name__ == "__main__":
    {"bind": bind, "infer": infer, "audit": audit}[sys.argv[1]](*sys.argv[2:])
