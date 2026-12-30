"""Concrete-only resolution and provider-partition sensitivity.
No choices use test labels. Evaluate all prespecified primary arms at both resolutions.
"""

from pathlib import Path
import json, sys, os
import numpy as np
from one_identity import load, digest, save
import area_rank as ar
import field_stats as fs
import field_engine as fe
import one_score as oscore


def run(planned, roster, root="new_panels", scores="testing_one", dest="resolution"):
    import paired_changes as c, anchors, generalize as gen
    import pilot

    plan = fe.checked("one_lock.json", planned)
    assert digest(__file__) == plan["files"]["one_native.py"]
    assert digest("one_states.json") == plan["files"]["one_states.json"]
    idx = fe.checked(Path(root) / "roster.json", roster)
    assert idx["planned"] == planned
    lock = fe.checked("lock.json", plan["prior"]["registration"])
    record = fe.checked("scoring.json", plan["prior"]["evaluation"])
    anchors.setup(0)
    domain = "concrete"
    base, xx = fe.inputs(root, domain, idx["test"][domain])
    ids = load(base / "manifest.json")["ids"]
    n = len(ids)
    first = np.array([int(k.split("_")[-1]) <= 303 for k in ids])
    assert all(first[:-1].astype(int) >= first[1:].astype(int))
    split = int(first.sum())
    assert split >= 2 and n - split >= 2
    for side in (256, 512):
        if side == 256:
            pix = xx
            p = np.load(base / "pos.npy", mmap_mode="r")
            total = fs.totals(np.load(base / "hw.npy"))
        else:
            pix = np.load(base / "native_x.npy", mmap_mode="c")
            p = np.load(base / "native_y.npy").astype("u1")
            total = np.ones_like(p)
            small = np.load(base / "pos.npy")
            np.testing.assert_array_equal(p.reshape(n, 256, 2, 256, 2).sum((2, 4)), small)
        assert p.shape == (n, side, side) and pix.shape == (*p.shape, 3)
        out = Path(dest) / str(side)
        out.mkdir(exist_ok=True, parents=True)
        grid = np.empty_like(pix)
        for j in range(0, n, 32):
            grid[j : j + 32] = c.from_uint(pix[j : j + 32], "hybrid", True)
        gh = fs.arrayhash(grid)
        for selector in plan["rules"]["arms"]:
            scope, arm = selector.split("/")
            entries = list(oscore.inventory(scope, record, lock, domain, [arm]))
            assert len(entries) == 15
            for k, folder, v in entries:
                f = out / (k + ".json")
                orig = load(Path(scores) / scope / domain / (k + ".json"))
                model = orig["model"]
                assert model["locked"] == roster and model["tensor"] == v["tensor"]
                if f.exists():
                    older = load(f)
                    assert (
                        older["tensor"] == v["tensor"]
                        and older["image_digest"] == gh
                        and older["sample"] == roster
                    )
                    continue
                state = gen.load_state({"state": v["tensor"]}, folder)
                raw = pilot.predict(state, grid, False)
                sig = fs.arrayhash(raw)
                assert raw.shape == p.shape
                if side == 256:
                    assert sig == model["logits"]
                rec = dict(
                    arm=arm,
                    source=v["source"],
                    seed=v["seed"],
                    tensor=v["tensor"],
                    sample=roster,
                    side=side,
                    logits=sig,
                    image_digest=gh,
                    tests={},
                )
                for name, sel in (
                    ("all", slice(None)),
                    ("first", slice(0, split)),
                    ("last", slice(split, None)),
                ):
                    h, _ = ar.evaluate(raw[sel], p[sel], total[sel], draws=0)
                    if side == 256 and name == "all":
                        assert h["cuts"]["0.01"]["r"] == orig["cuts"]["0.01"]["r"]
                    rec["tests"][name] = dict(
                        cuts=h["cuts"], ap=h["ap"], n=len(raw[sel]), P=h["P"], N=h["N"]
                    )
                if k.startswith("0_0_"):
                    # A deterministic illustration only. Keep the same camera frames in all panels.
                    if not f.with_suffix(".npz").exists():
                        with f.with_suffix(".npz").open("xb") as buf:
                            np.savez_compressed(buf, raw=raw)
                save(f, rec)
                del raw, state
                print(side, k, round(rec["tests"]["all"]["cuts"]["0.01"]["r"] * 100, 3), flush=True)
        del grid, pix, p, total
    print("finished")


if __name__ == "__main__":
    run(*sys.argv[1:])
