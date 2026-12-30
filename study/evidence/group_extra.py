"""Post-primary dependency and workload stresses. No physical site labels are inferred.
Use the unchanged verification and reconstruction routine from rescore_fields.
"""

from pathlib import Path
import sys, math, time, json, argparse, hashlib
import numpy as np
from scipy.cluster.hierarchy import linkage, cut_tree
from scipy.special import expit
import area_rank as ar, field_stats as fs, rescore_fields as rf


def partition(x):
    n = len(x)
    g = math.ceil(math.sqrt(n))
    assert x.shape[1:] == (256, 256, 3) and x.dtype == np.uint8
    blocks = np.zeros(n, dtype=np.int32)
    for i, j in enumerate(np.array_split(np.arange(n), g)):
        blocks[j] = i
    cell = x.reshape(n, 16, 16, 16, 16, 3).mean((2, 4), dtype=np.float64).reshape(n, -1)
    groups = cut_tree(linkage(cell, method="ward"), n_clusters=[g])[:, 0].astype("i4")
    assert len(set(groups)) == g and len(set(blocks)) == g
    return dict(batch=blocks, appearance=groups)


def cover(raw, pos, old):
    ids = []
    hits = []
    chance = []
    for j in range(0, len(raw), 32):
        b = expit(raw[j : j + 32])
        shape = (len(b), 16, 16, 16, 16)
        mean = b.reshape(shape).mean((2, 4), dtype=np.float64).reshape(len(b), 256)
        order = np.argsort(-mean, axis=1, kind="stable")[:, :13]
        vals = pos[j : j + 32].reshape(shape).sum((2, 4), dtype=np.int64).reshape(len(b), 256)
        count = (vals > 0).sum(1)
        w = np.arange(13)
        miss = np.maximum(0, 256 - count[:, None] - w[None]) / (256 - w)
        chance.append(1 - np.cumprod(miss, 1))
        ids.append(order)
        hits.append(np.take_along_axis(vals, order, axis=1))
    a, b, c = map(np.concatenate, (ids, hits, chance))
    np.testing.assert_array_equal(a[:, 0], old["grid_id"])
    np.testing.assert_array_equal(b[:, 0], old["grid_pos"])
    np.testing.assert_array_equal(c[:, 0], old["random"])
    return dict(top=a, captured=b, chance=c)


def analyze(f, root, report, task, out, indices):
    started = time.perf_counter()
    raw = np.load(f, mmap_mode="r")
    meta = json.loads(Path(report).read_bytes())
    assert meta["model"]["logits"] == fs.arrayhash(raw)

    def grid(name):
        return np.load(root / (name + ".npy"), mmap_mode="r")

    p = grid("pos")
    v = grid("void") if (root / "void.npy").exists() else None
    t = fs.totals(grid("hw"), v)
    groups = partition(grid("x"))
    blocks = root.name
    with np.load(Path(report).with_suffix(".npz")) as d:
        obs = cover(raw, p, d)
        u0 = d["draws"][0]
    obs["hash"] = np.asarray(meta["model"]["logits"])
    for j, (label, parents) in enumerate(groups.items()):
        seed = 9187229 + 2 * j + int(blocks == "uk")
        h, r = ar.evaluate(raw, p, t, parents=parents, draws=10000, seed=seed, budgets=(0.01,))
        assert h["P"] == meta["P"] and h["N"] == meta["N"]
        assert len(r) == 10001 and r[0] == meta["cuts"]["0.01"]["r"] == u0
        obs[label] = r
        obs[label + "_groups"] = parents
    rf.dump(out, obs)
    print("checked", out.stem, blocks, round(time.perf_counter() - started, 2), flush=True)
    return fs.fingerprint(out)


if __name__ == "__main__":
    # "removal" selects the exact primary scope and the prior .npz verification path.
    # Only the postprocessing function and the new output root differ from that route.
    rf.compute = analyze
    for collection in sys.argv[2:]:
        assert collection in ("uk", "bridge")
        args = argparse.Namespace(
            task="removal",
            sha=sys.argv[1],
            scope="common",
            data=collection,
            workers=3,
            record="scoring.json",
            inputs="panels",
            origin="trial",
            out="blocks",
            arms=None,
            scratch="/dev/shm",
        )
        rf.run(args)
