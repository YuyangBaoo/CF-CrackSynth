"""Post-primary checks with shared training starts, visual and file blocks and field inspection tiles.
All intervals are conditional and descriptive. Physical sites cannot be inferred from these groupings.
"""

from pathlib import Path
import json, sys, hashlib, csv
import numpy as np

DOMAINS = ("bridge", "uk")
ARMS = ("union", "direct", "union_shuffle")


def read(f):
    return json.loads(f.read_bytes())


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def central(x):
    b = x[1:]
    b = b[np.isfinite(b)]
    assert len(b) >= 9500
    return dict(
        pp=100 * x[0], bounds=(100 * np.quantile(b, [0.0125, 0.9875])).tolist(), valid=len(b)
    )


def cross(data, source):
    assert data.shape == (5, 3, 10001)
    rng = np.random.default_rng(9187298 + int(source))
    take = rng.integers(0, 5, size=(5, 1, 10000)) if source else np.arange(5)[:, None, None]
    seed = rng.integers(0, 3, size=(5, 3, 10000))
    z = data[take, seed, np.arange(1, 10001)]
    return np.r_[data[:, :, 0].mean(), z.mean((0, 1))]


def get(runs, extra, save):
    runs, extra, dest = map(Path, (runs, extra, save))
    dest.mkdir(parents=True, exist_ok=True)
    labels = ["photo", "batch", "appearance"]
    trials = np.zeros((3, 2, 3, 5, 3, 10001), np.float64)
    seen = {}
    units = {}
    raw = []
    audit = {}
    for di, code in enumerate(DOMAINS):
        for ai, arm in enumerate(ARMS):
            for i in range(5):
                for j in range(3):
                    name = f"{i}_{j}_{arm}"
                    f = runs / "common" / code / (name + ".npz")
                    info = read(f.with_suffix(".json"))
                    assert digest(f) == info["rows_sha256"]
                    add = extra / "removal/common" / code / (name + ".npz")
                    with np.load(f) as a, np.load(add) as z:
                        assert z["hash"].item() == info["model"]["logits"]
                        audit[code + "/" + name] = [digest(f), digest(add)]
                        for k, part in enumerate(labels):
                            scores = a["draws"] if k == 0 else z[part]
                            trials[k, di, ai, i, j] = scores
                            assert scores[0] == a["draws"][0]
                            if k:
                                g = z[part + "_groups"]
                                key = code + "_" + part
                                if key in seen:
                                    np.testing.assert_array_equal(g, seen[key])
                                else:
                                    seen[key] = g
                                    sizes = np.bincount(g)
                                    units[key] = dict(
                                        groups=len(sizes),
                                        smallest=int(sizes.min()),
                                        largest=int(sizes.max()),
                                        members=g.tolist(),
                                    )
                        p = a["pos"]
                        assert p.sum() == info["P"]
                        n = len(p)
                        defined = p > 0
                        blocks = z["captured"]
                        random = z["chance"]
                        assert np.all((blocks >= 0)) and np.all(blocks.sum(1) <= p)
                        assert np.all(np.diff(random, axis=1) >= 0)
                        np.testing.assert_array_equal(z["top"][:, 0], a["grid_id"])
                        np.testing.assert_array_equal(blocks[:, 0], a["grid_pos"])
                        np.testing.assert_array_equal(random[:, 0], a["random"])
                        for k in [1, 3, 13]:
                            panel = blocks[:, :k]
                            tp = panel.sum(1)
                            raw.append(
                                dict(
                                    domain=code,
                                    arm=arm,
                                    source=i,
                                    seed=j,
                                    tiles=k,
                                    images=n,
                                    positive_photos=int(defined.sum()),
                                    hits=int((tp > 0).sum()),
                                    expected=float(random[:, k - 1].sum()),
                                    false_cells=int((panel == 0).sum()),
                                    total_cells=n * k,
                                    hit_positive=float(np.mean(tp[defined] > 0)),
                                    recall=float(tp.sum() / p.sum()),
                                    macro=float(np.mean(tp[defined] / p[defined])),
                                    random_recall=k / 256,
                                )
                            )
    compare = {}
    for label, values in zip(labels, trials):
        for i, name in enumerate(ARMS[1:], 1):
            z = values[:, 0] - values[:, i]
            both = z.mean(0)
            compare[label + "_" + name] = dict(
                overall=central(both.mean((0, 1))),
                by_domain=[central(x.mean((0, 1))) for x in z],
                seeds_within_source=central(cross(both, False)),
                sources_and_seeds=central(cross(both, True)),
            )
    summary = []
    for d in DOMAINS:
        for arm in ARMS:
            for k in [1, 3, 13]:
                subset = [r for r in raw if (r["domain"], r["arm"], r["tiles"]) == (d, arm, k)]
                assert len(subset) == 15
                row = dict(domain=d, arm=arm, tiles=k)
                row.update(
                    {
                        v: float(np.mean([r[v] for r in subset]))
                        for v in subset[0]
                        if v not in ("domain", "arm", "source", "seed", "tiles")
                    }
                )
                summary.append(row)
    for name, rows in [("inspection", raw), ("averages", summary)]:
        with (dest / (name + ".csv")).open("x", encoding="utf8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
    for key, record in [("checks", compare), ("groups", units), ("hashes", audit)]:
        with (dest / (key + ".json")).open("x") as f:
            json.dump(record, f, sort_keys=True, allow_nan=False, indent=1)
    print("runs", len(audit), "workloads", len(raw))
    for k, v in compare.items():
        print(
            k,
            *[
                np.round(v[t]["bounds"], 3)
                for t in ("overall", "seeds_within_source", "sources_and_seeds")
            ],
        )


if __name__ == "__main__":
    get(*sys.argv[1:])
