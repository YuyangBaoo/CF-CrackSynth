"""Descriptive whole-level flagging policies. See AREA_CHECK.md.
The target annotation arrays never enter a cutoff. Validate on simple labeled arrays using 'test'.
"""

from pathlib import Path
import argparse, sys, json, time, hashlib
import numpy as np
from field_stats import totals, arrayhash
from paired_history import load, save, savecsv, hashfile
from area_rank import bin_key
from one_score import inventory
from field_engine import checked

ARMS = {
    "common": ["source", "H", "direct", "direct_screened", "union_shuffle", "union"],
    "single": ["one_conf", "one_direct"],
    "mechanism": ["union_self"],
    "strong": ["original"],
}
DOMAINS = ("bridge", "uk", "concrete")


def budget(raw, weight):
    assert (
        raw.shape == weight.shape
        and raw.dtype == np.float32
        and weight.dtype.kind in ("b", "i", "u")
    )
    assert weight.min() >= 0
    # Locate the bin containing the first level that cannot be admitted.
    counts = np.zeros(65536, dtype=np.int64)
    for j in range(0, len(raw), 40):
        sl = slice(j, j + 40)
        counts += np.bincount(
            bin_key(raw[sl]).ravel(), weights=weight[sl].ravel(), minlength=65536
        ).astype("int64")
    total = int(counts.sum())
    assert 0 < total < 2**53
    target = total // 100
    cross = int(np.searchsorted(np.cumsum(counts[::-1]), target, side="right"))
    idx = 65535 - cross
    above = int(counts[idx + 1 :].sum())
    assert above <= target < above + int(counts[idx])
    packs = []
    for j in range(0, len(raw), 40):
        sl = slice(j, j + 40)
        b = raw[sl]
        w = weight[sl]
        chosen = (bin_key(b) == idx) & (w > 0)
        if chosen.any():
            packs.append((b[chosen], w[chosen]))
    # Resolve all raw values in that bin, even when many collapse at the float sigmoid.
    z = np.concatenate([v for v, w in packs])
    mass = np.concatenate([w for v, w in packs])
    levels, inv = np.unique(z, return_inverse=True)
    order = np.bincount(inv.ravel(), weights=mass.ravel()).astype("int64")[::-1]
    level = int(np.searchsorted(np.cumsum(order), target - above, side="right"))
    threshold = levels[::-1][level]
    admitted = above + int(order[:level].sum())
    tied = int(order[level])
    assert admitted <= target < admitted + tied
    yes = 0
    equal = 0
    for j in range(0, len(raw), 40):
        sl = slice(j, j + 40)
        yes += int(weight[sl][raw[sl] > threshold].sum())
        equal += int(weight[sl][raw[sl] == threshold].sum())
    assert yes == admitted and equal == tied
    return dict(
        greater_than=float(threshold),
        total=total,
        cap=target,
        used=admitted,
        tied=tied,
        slack=target - admitted,
    )


def calibrate(state, ref):
    from contexts import calibration_set, predict

    digest, x, y = calibration_set(ref["source"], ref["view"])
    assert digest == ref["calibration"]
    val = predict(state, x, False)
    assert val.shape == y.shape and np.all((y == 1) | (y == 0))
    spec = budget(val, y == 0)
    spec["logits"] = arrayhash(val)
    spec["validation"] = digest
    spec["positive"] = int(y.sum())
    spec["found"] = int(y[val > spec["greater_than"]].sum())
    return spec


def record_policy(raw, all_area, spec):
    per = []
    for j in range(0, len(raw), 40):
        sl = slice(j, j + 40)
        m = raw[sl] > spec["greater_than"]
        per.extend(np.sum(all_area[sl] * m, (1, 2), dtype=np.int64).tolist())
    return dict(level=spec, flagged=per)


def outcomes(raw, valid, positive, rule):
    """Apply exactly the cut from the score-and-size stage."""
    z = []
    for j in range(0, len(raw), 40):
        sl = slice(j, j + 40)
        m = raw[sl] > rule["level"]["greater_than"]
        tp = np.sum(positive[sl] * m, (1, 2), dtype=np.int64)
        total = np.sum(valid[sl] * m, (1, 2), dtype=np.int64)
        z.append(np.stack((tp, total - tp), 1))
    a = np.concatenate(z)
    assert np.all(a.sum(1) <= rule["flagged"]) and a.min() >= 0
    return a.tolist()


def compute(group, root, entry, old, study, only, folder, scopes):
    import contexts as q, paired_changes as c, anchors, generalize as gen
    from pilot import predict

    anchors.setup(0)
    inputdir = Path(root) / group
    doc = checked(inputdir / "manifest.json", entry["manifest"])
    # Only image data and acquisition dimensions are required here.
    for key in ["hw", "x"]:
        assert hashfile(inputdir / (key + ".npy")) == doc["files"][key]
    xx = np.load(inputdir / "x.npy", allow_pickle=False)
    hw = np.load(inputdir / "hw.npy", allow_pickle=False)
    all_area = totals(hw)
    assert len(xx) == doc["n"] and all_area.shape == xx.shape[:3]
    assert int(all_area.sum()) == int(hw.astype(np.int64).prod(1).sum())
    if any(s != "strong" for s in scopes):
        grid = np.concatenate(
            [c.from_uint(xx[i : i + 128], "hybrid", True) for i in range(0, len(xx), 128)]
        )
    valid = truth = None
    for scope in scopes:
        for key, path, ref in inventory(scope, old, load("lock.json"), group, ARMS[scope]):
            if only and key not in only:
                continue
            target = Path(folder) / scope / group
            target.mkdir(parents=True, exist_ok=True)
            out = target / (key + ".json")
            previous = (
                Path("testing_one" if group == "concrete" or scope == "single" else "trial")
                / scope
                / group
                / (key + ".json")
            )
            earlier = load(previous)
            assert earlier["identity"] == entry["manifest"] and earlier["model"]["locked"] == study
            assert all(earlier["model"][k] == v for k, v in ref.items())
            if out.exists():
                assert load(out)["base"] == hashfile(previous) and load(out)[
                    "implementation"
                ] == hashfile(__file__)
                continue
            t = time.perf_counter()
            if scope == "strong":
                import decoder_check as dc, decoder_freeze as df

                assert key == "original"
                net, head, orig = df.prepare()
                assert anchors.state_hash(orig) == ref["tensor"]
                feat = dc.features(net, xx, head, host=True)
                raw = dc.predict(head, feat)
                cal = None
                del feat, net, head
            else:
                state = gen.load_state({"state": ref["tensor"]}, path)
                assert anchors.state_hash(state) == ref["tensor"] and ref["view"] == "hybrid"
                raw = predict(state, grid, False)
                cal = calibrate(state, ref)
                del state
            assert arrayhash(raw) == earlier["model"]["logits"]
            checks = {"area": record_policy(raw, all_area, budget(raw, all_area))}
            assert sum(checks["area"]["flagged"]) == checks["area"]["level"]["used"]
            if cal is not None:
                checks["source"] = record_policy(raw, all_area, cal)
            fixed = out.with_suffix(".cuts.json")
            save(
                fixed,
                dict(
                    method=key,
                    sign=checks,
                    labels_used=False if cal is None else "source only",
                    tensor=ref["tensor"],
                    logits=earlier["model"]["logits"],
                    panel=entry["manifest"],
                ),
            )
            # No fitting, model choice or adjustment to any cut is permitted here.
            if valid is None:
                for name, h in entry["reference"].items():
                    assert hashfile(inputdir / name) == h
                truth = np.load(inputdir / "pos.npy", allow_pickle=False, mmap_mode="r")
                valid = all_area
                if group == "bridge":
                    valid = totals(
                        hw, np.load(inputdir / "void.npy", allow_pickle=False, mmap_mode="r")
                    )
                assert np.all(truth <= valid)
            detect = {a: outcomes(raw, valid, truth, y) for a, y in checks.items()}
            count = lambda v: np.sum(v, (1, 2), dtype=np.int64).tolist()
            save(
                out,
                dict(
                    base=hashfile(previous),
                    cuts=hashfile(fixed),
                    implementation=hashfile(__file__),
                    area=count(all_area),
                    valid=count(valid),
                    positive=count(truth),
                    counts=detect,
                ),
            )
            print(
                group,
                scope,
                key,
                checks["area"]["level"]["slack"],
                round(time.perf_counter() - t, 3),
                flush=True,
            )
            del raw


def main(base, studies, scopes, only):
    old = load("scoring.json")
    assert old["models"] == hashfile("models.json") and old["lock"] == hashfile("lock.json")
    plan = load("one_lock.json")
    assert plan["prior"]["evaluation"] == hashfile("scoring.json") and plan["files"][
        "one_states.json"
    ] == hashfile("one_states.json")
    for g in studies:
        assert g in DOMAINS
        if g == "concrete":
            rec = load("new_panels/roster.json")
            assert rec["planned"] == hashfile("one_lock.json")
            ix = rec["test"][g]
            root = "new_panels"
            lock = hashfile("new_panels/roster.json")
        else:
            ix = old["test"][g]
            root = "panels"
            lock = hashfile("scoring.json")
        compute(g, root, ix, old, lock, only, base, scopes)


def test():
    rng = np.random.default_rng(91871111)
    tests = 0
    for size in (1, 11, 101, 211, 2017):
        for r in range(80):
            raw = rng.normal(size=(size, 3)).astype("f")
            if r % 4 == 0:
                raw = np.rint(raw * 100) / 100
            if r % 4 == 1:
                raw.fill(1.0)
            if r % 4 == 2:
                raw = raw * 1024.0
            if r % 4 == 3:
                raw[: size // 3] = np.float32(10) + np.float32(1.0e-6)
            mass = rng.integers(0, 9, size=raw.shape, dtype=np.uint16)
            if r % 3 == 0:
                mass = mass > 3
            if not mass.any():
                mass[0, 0] = 1
            t = budget(raw, mass)
            order = np.argsort(-raw.ravel(), kind="stable")
            running = np.cumsum(mass.ravel()[order], dtype=np.int64)
            lev = raw.ravel()[order][np.flatnonzero(running > int(mass.sum()) // 100)[0]]
            assert t["greater_than"] == float(lev)
            assert int(mass[raw > lev].sum()) == t["used"] and t["used"] <= t["cap"]
            tests += 1
    print(
        tests,
        "ordered weighted tail checks passed, including ties, masked pixels and extreme logits.",
    )


if __name__ == "__main__":
    if sys.argv[1] == "test":
        test()
    else:
        p = argparse.ArgumentParser()
        p.add_argument("out")
        p.add_argument("data")
        p.add_argument("--scopes", default=",".join(ARMS))
        p.add_argument("--keys", default="")
        x = p.parse_args()
        main(x.out, x.data.split(","), x.scopes.split(","), x.keys.split(",") if x.keys else [])
