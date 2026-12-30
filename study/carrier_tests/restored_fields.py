"""Transfer after an identical restoration of native foreground. Only previously used inventories.
Each schedule receives exactly the same carriers, synthetic pixels, and source.
New restricted-verification inventories are not eligible for this experiment.
"""

from pathlib import Path
import concurrent.futures as cf
import multiprocessing as mp
import time
import uuid
import sys
import numpy as np
from survey_run import roster, grid_and_area, output, FOLLOW
from field_engine import collect, checked
from field_stats import process, arrayhash
from one_identity import load, digest

STREAM = dict(bridge=918721, uk=918722, concrete=918731, distress=918732)
ARMS = [
    a + "_" + b
    for a in ("full", "edits", "random", "top", "whole", "entropy")
    for b in ("union", "union_self")
]


def run(
    groups,
    sources="01234",
    schedule="012",
    arms="all",
    workers="2",
    base="trial_matched",
    target="matched_fields",
    scratch="/dev/shm",
):
    import anchors

    anchors.setup(0)
    base = Path(base)
    scratch = Path(scratch) / ("tiles_" + uuid.uuid4().hex[:16])
    scratch.mkdir()
    jobs = []
    indices = [s + "_" + j + "_" for s in sources for j in schedule]
    names = ARMS if arms == "all" else arms.split(",")
    assert set(names) <= set(ARMS)
    with cf.ProcessPoolExecutor(int(workers), mp_context=mp.get_context("spawn")) as pool:
        for d in groups.split(","):
            assert d in STREAM
            folder, h, old, _ = roster(d, None)
            data = old if d in ("bridge", "uk") else checked("new_panels/roster.json", FOLLOW)
            for name, sha in data["test"][d]["reference"].items():
                assert digest(folder / name) == sha
            grid, totals = grid_and_area(folder, h, d)
            del totals
            dest = Path(target) / d
            dest.mkdir(parents=True, exist_ok=True)
            n = 0
            for idx in indices:
                lead = load(Path("trial_tiles") / "fit" / (idx + "direct.json"))
                for arm in names:
                    key = idx + arm
                    fit = base / "fit" / (key + ".json")
                    rec = load(fit)
                    assert rec["view"] == "hybrid" and rec["arm"] == arm
                    assert rec["code"] == digest("matched_truth.py")
                    anchor = Path("trial_tiles") / "fit" / (idx + rec["assignment"] + ".json")
                    assert (
                        digest(anchor) == rec["direct"]
                        and load(anchor)["queried"] == rec["queried"]
                    )
                    assert all(
                        rec[k] == lead[k]
                        for k in (
                            "production",
                            "carrier_digest",
                            "seed",
                            "source",
                            "source_digest",
                            "anchor",
                        )
                    )
                    meta = dict(
                        collection=d,
                        cut=rec["source_val"]["threshold"],
                        tensor=rec["state"],
                        record=digest(fit),
                        view=rec["view"],
                        source=rec["source"],
                        seed=rec["seed"],
                        arm=arm,
                        scope="restored",
                    )
                    out = dest / (key + ".json")
                    n += 1
                    if out.exists():
                        prior = load(out)
                        assert prior["identity"] == h and prior["rows_sha256"] == digest(
                            out.with_suffix(".npz")
                        )
                        assert prior["draws"] == 2000 and prior["seed_resample"] == STREAM[d]
                        assert all(prior["model"][k] == v for k, v in meta.items())
                        continue
                    while len(jobs) >= int(workers) + 1:
                        collect(jobs)
                    start = time.monotonic()
                    raw = output(key, meta, base / "weights", grid)
                    meta.update(logits=arrayhash(raw), elapsed=time.monotonic() - start)
                    path = scratch / (key + ".npy")
                    with path.open("xb") as f:
                        np.save(f, raw, allow_pickle=False)
                    del raw
                    jobs.append(
                        (pool.submit(process, path, folder, out, meta, 2000, STREAM[d]), path)
                    )
                    print(d, key, n, len(indices) * len(names), flush=True)
            collect(jobs, True)
            assert not jobs
            del grid
            print("complete", d, n, flush=True)
    scratch.rmdir()


if __name__ == "__main__":
    run(*sys.argv[1:])
