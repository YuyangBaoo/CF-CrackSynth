"""Reconstruction of fixed score maps followed by separate partial-reference audits.
The model receives images only. For each ranking, prefix() can obtain a label
only by requesting the corresponding cell. It never sees a per-panel count.
"""

from pathlib import Path
import sys, time, argparse
import numpy as np
from one_identity import digest, load, save
from field_engine import checked
from field_stats import arrayhash, totals
from one_score import inventory
from survey_pair import partial_rank, get_probes, compare, signature

STUDY = "c12b762b4c357a3e3fa8ceb68eeb7e24ad352a458c7f2f38a9bdb28adb522993"
FOLLOW = "a46486bcdde6897c26110b64d1eb975082e4978e4d2dfe9593e02691ea07e61e"
STREAM = {
    "uk": 918740,
    "bridge": 918741,
    "concrete": 918742,
    "distress": 918743,
    "tunnel": 918744,
    "sz": 918745,
}
SCOPES = {
    "common": ["union", "direct", "union_shuffle", "H"],
    "mechanism": ["union_self"],
    "single": ["one_conf", "one_direct"],
}
CONTRASTS = {
    "direct": ("union", "direct"),
    "shuffle": ("union", "union_shuffle"),
    "hard": ("union", "H"),
    "confidence": ("union", "union_self"),
    "single": ("one_conf", "one_direct"),
    "replacement": ("one_conf", "union"),
}


class Disclose:
    def __init__(self, folder):
        self._arr = np.load(Path(folder) / "pos.npy", mmap_mode="r", allow_pickle=False).reshape(-1)
        self.draws = 0

    def __call__(self, idx):
        assert idx.dtype in (np.int32, np.int64) and idx.ndim == 1
        assert len(idx) > 0 and idx.min() >= 0 and idx.max() < len(self._arr)
        self.draws += len(idx)
        return self._arr[idx]


def roster(d, extra):
    plan = checked("one_lock.json", STUDY)
    old = checked("scoring.json", plan["prior"]["evaluation"])
    book = checked("lock.json", plan["prior"]["registration"])
    assert digest("one_states.json") == plan["files"]["one_states.json"]
    if d in ("bridge", "uk"):
        root = Path("panels")
        expected = old["test"][d]["manifest"]
    elif d in ("concrete", "distress"):
        root = Path("new_panels")
        m = checked(root / "roster.json", FOLLOW)
        expected = m["test"][d]["manifest"]
    else:
        assert d in ("sz", "tunnel") and extra is not None
        root = Path("audit_inputs")
        m = checked(root / "record.json", extra)
        expected = m["test"][d]["manifest"]
    return root / d, expected, old, book


def grid_and_area(folder, expected, d):
    import paired_changes

    h = checked(folder / "manifest.json", expected)
    obs = h["n"]
    assert h["collection"] == d and h["ids"] == sorted(set(h["ids"])) and obs == len(h["ids"])
    for k in ("hw", "x"):
        assert digest(folder / (k + ".npy")) == h["files"][k]
    hw = np.load(folder / "hw.npy", allow_pickle=False)
    ignore = None
    if d == "bridge":
        assert (
            digest(folder / "void.npy") == load("scoring.json")["test"][d]["reference"]["void.npy"]
        )
        ignore = np.load(folder / "void.npy", mmap_mode="r")
    t = totals(hw, ignore)
    assert t.shape == (obs, 256, 256)
    xx = np.load(folder / "x.npy", mmap_mode="c")
    assert xx.shape == (*t.shape, 3)
    grid = np.empty_like(xx)
    for i in range(0, obs, 32):
        grid[i : i + 32] = paired_changes.from_uint(xx[i : i + 32], "hybrid", True)
    del xx
    return grid, t


def models(d, old, book, arms):
    choices = {}
    for scope, kinds in SCOPES.items():
        select = [k for k in kinds if k in arms]
        if not select:
            continue
        for key, folder, state in inventory(scope, old, book, d, select):
            assert state["view"] == "hybrid"
            choices[key] = (scope, folder, state)
    assert len(choices) == len(arms) * 15
    return choices


def output(key, state, folder, grid):
    import generalize as gen, anchors, pilot

    net = gen.load_state({"state": state["tensor"]}, folder)
    assert anchors.state_hash(net) == state["tensor"]
    raw = pilot.predict(net, grid, False)
    assert raw.shape == grid.shape[:-1] and raw.dtype == np.float32
    return raw


def reach(d, folder, t):
    active = Disclose(folder)
    addr = None
    if d in ("sz", "tunnel"):
        # The sampling addresses are derived solely from dimensions and the fixed stream.
        with np.load(folder / "probes.npz", allow_pickle=False) as v:
            assert int(v["seed"]) == STREAM[d] and v["ids"].shape == (2048,)
            addr = dict(ids=v["ids"], labels=v["labels"])
    sample = get_probes(t, active, STREAM[d], 2048, addr)
    assert active.draws == len(sample[0].ids)
    return sample


def run(args):
    import anchors

    anchors.setup(0)
    kinds = args.tests.split(",")
    assert all(name in CONTRASTS for name in kinds)
    arms = sorted({t for k in kinds for t in CONTRASTS[k]})
    for d in args.panels.split(","):
        folder, expected, old, book = roster(d, args.inventory)
        plan = models(d, old, book, arms)
        grid, t = grid_and_area(folder, expected, d)
        dest = Path(args.out) / d
        dest.mkdir(exist_ok=True, parents=True)
        info = {
            "collection": d,
            "samples": len(t),
            "mass": signature(t),
            "manifest": expected,
            "processed": arrayhash(grid),
            "population": int(t.sum(dtype=np.int64)),
            "routines": {
                k: digest(k) for k in ("survey_run.py", "survey_pair.py", "rank_envelope.py")
            },
        }
        sample = reach(d, folder, t)
        info["sample"] = sample[1]
        N = info["population"]
        for a in args.sources:
            for b in args.seeds:
                begin = time.perf_counter()
                ident = a + "_" + b
                ix = dest / ident
                record = ix / "result.json"
                if record.exists():
                    prev = load(record)
                    assert prev["panel"] == info and list(sorted(prev["comparisons"])) == sorted(
                        kinds
                    )
                    assert all(
                        digest(ix / (k + ".npz")) == v["curve"] for k, v in prev["records"].items()
                    )
                    continue
                if ix.exists():
                    raise RuntimeError(f"Inspect partial output {ix}")
                ix.mkdir()
                available = {}
                for arm in arms:
                    key = ident + "_" + arm
                    scope, path, v = plan[key]
                    raw = output(key, v, path, grid)
                    log = dict(
                        tensor=v["tensor"],
                        scope=scope,
                        scores=arrayhash(raw),
                        source=v["source"],
                        seed=v["seed"],
                        arm=arm,
                    )
                    oracle = Disclose(folder)
                    available[arm] = partial_rank(raw, t, oracle, log, key, ix)
                    assert oracle.draws == len(available[arm][0].ids)
                    del raw
                    print(d, key, oracle.draws, flush=True)
                comparisons = {}
                for name in kinds:
                    first, second = CONTRASTS[name]
                    comparisons[name] = compare(
                        available[first], available[second], sample, N, len(grid), 0.025
                    )
                records = {z[2]["key"]: z[2] for z in available.values()}
                save(
                    record, dict(panel=info, match=ident, comparisons=comparisons, records=records)
                )
                del available
                print(
                    "complete",
                    d,
                    ident,
                    len(comparisons),
                    round(time.perf_counter() - begin, 1),
                    flush=True,
                )
        del grid, t


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("panels")
    p.add_argument("--tests", default=",".join(CONTRASTS))
    p.add_argument("--sources", default="01234")
    p.add_argument("--seeds", default="012")
    p.add_argument("--inventory")
    run(p.parse_args())
