"""A separate operational diagnostic of two frozen crack rankings.

Units here are fixed, nonoverlapping windows. One query gives one binary
answer. A positive window may contain many cracks, and neighboring windows
may touch the same crack. These are neither connected regions nor readers.
"""

from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
from survey_run import roster, grid_and_area, output, models
from one_identity import digest, load, save
from field_stats import arrayhash
from survey_verify import csvout

ALLOWANCES = (1, 5, 6)
ARMS = ("direct", "union")


def scores(raw):
    n, h, w = raw.shape
    assert (h, w) == (256, 256)
    s = np.empty((n, 256), np.float64)
    for a in range(0, n, 32):
        z = expit(raw[a : a + 32])
        s[a : a + len(z)] = (
            z.reshape(-1, 16, 16, 16, 16).mean((2, 4), dtype=np.float64).reshape(-1, 256)
        )
    assert np.isfinite(s).all()
    return s.ravel()


class Windows:
    def __init__(self, grid):
        assert grid.shape[1:] == (256, 256)
        self.a = grid.reshape(-1, 16, 16, 16, 16)
        self.n = len(grid)
        self.read = 0

    def __call__(self, ids):
        assert len(ids) and 0 <= ids.min() and ids.max() < self.n * 256
        part = self.a[ids // 256, ids // 16 % 16, :, ids % 16, :]
        assert part.shape == (len(ids), 16, 16)
        self.read += len(ids)
        return (part > 0).any((1, 2))


def take(rank, oracle, allowance):
    """Issue exactly the prefix through the first over-budget empty window."""
    need = int(allowance) + 1
    offset = 0
    answers = []
    while need > 0 and offset < len(rank):
        stop = min(len(rank), offset + need, offset + 4096)
        v = oracle(rank[offset:stop])
        assert v.dtype == np.bool_ and len(v) == stop - offset
        need -= int((~v).sum())
        answers.append(v)
        offset = stop
    truth = np.concatenate(answers)
    assert need >= 0 and (need == 0 or offset == len(rank))
    k = offset - int(need == 0)
    assert need or not truth[-1]
    assert int((~truth[:k]).sum()) <= allowance
    if k < len(rank):
        assert int((~truth[:k]).sum()) == allowance
    return rank[:offset], truth, k


def stats(ids, bits, k, limit, n):
    assert len(ids) == len(bits)
    fp = int((~bits[:k]).sum())
    tp = int(bits[:k].sum())
    assert tp + fp == k and (fp == limit or k == 256 * n)
    fixed = min(limit, len(ids))
    assert fixed <= k
    hits = ids[:k][bits[:k]]
    risks = np.bincount(ids[:k][~bits[:k]] // 256, minlength=n)
    return dict(
        read=len(ids),
        positives=tp,
        empty=fp,
        flagged=k,
        hit_photos=len(np.unique(hits // 256)),
        flagged_photos=len(np.unique(ids[:k] // 256)),
        worst_empty=int(risks.max()),
        fixed_hits=int(bits[:fixed].sum()),
        fixed_empty=int((~bits[:fixed]).sum()),
        fixed_photos=len(np.unique(ids[:fixed][bits[:fixed]] // 256)),
        path=arrayhash(ids),
        answers=arrayhash(bits),
    )


def pair(queries, truth, rate, count):
    n = count
    budget = n * rate
    used, records = [], {}
    for arm in ARMS:
        ranks = queries[arm]
        oracle = Windows(truth)
        ids, bits, k = take(ranks, oracle, budget)
        assert oracle.read == len(ids)
        used.append(ids)
        records[arm] = stats(ids, bits, k, budget, n)
    u = np.union1d(*used)
    a, b = [records[k] for k in ARMS]
    assert a["empty"] == b["empty"]
    return dict(
        budget=budget,
        unique=len(u),
        union=arrayhash(u),
        frames=len(np.unique(u // 256)),
        direct=a,
        union_model=b,
        gain=b["positives"] - a["positives"],
    )


def run(dst, d, restricted, receipt=None, sources="01234", seeds="012"):
    import anchors

    anchors.setup(0)
    assert d in ("uk", "concrete", "tunnel", "sz")
    dest = Path(dst) / d
    dest.mkdir(parents=True, exist_ok=True)
    folder, m, old, book = roster(d, receipt)
    grid, area = grid_and_area(folder, m, d)
    assert area.min() > 0
    del area
    table = models(d, old, book, ARMS)
    y = np.load(folder / "pos.npy", mmap_mode="r")
    n = len(y)
    assert grid.shape[:3] == y.shape
    for source in sources:
        for seed in seeds:
            idx = source + "_" + seed
            f = dest / (idx + ".json")
            prev = Path(restricted) / d / idx / "result.json"
            base = load(prev)
            assert base["panel"]["manifest"] == m
            if f.exists():
                assert load(f)["upstream"] == digest(prev)
                continue
            ranks = {}
            for arm in ARMS:
                k = idx + "_" + arm
                scope, home, ref = table[k]
                raw = output(k, ref, home, grid)
                earlier = base["records"][k]
                assert ref["tensor"] == earlier["tensor"] and arrayhash(raw) == earlier["scores"]
                ranks[arm] = np.argsort(-scores(raw), kind="stable").astype(np.int32)
                del raw
            evidence = {str(r): pair(ranks, y, r, n) for r in ALLOWANCES}
            # Separate complete audit after the three window experiments for this pair.
            truth = y.reshape(n, 16, 16, 16, 16).sum(axis=(2, 4), dtype=np.int64).ravel() > 0
            for arm in ARMS:
                q = ranks[arm]
                negatives = np.flatnonzero(~truth[q])
                for r in ALLOWANCES:
                    k = int(negatives[r * n]) if r * n < len(negatives) else len(q)
                    report = evidence[str(r)]["direct" if arm == "direct" else "union_model"]
                    assert k == report["flagged"]
                    assert int(truth[q[:k]].sum()) == report["positives"]
                    assert report["answers"] == arrayhash(truth[q[: report["read"]]])
            save(
                f,
                dict(
                    upstream=digest(prev),
                    images=n,
                    positive_windows=int(truth.sum()),
                    match=idx,
                    collection=d,
                    visits=evidence,
                ),
            )
            print("checked", d, idx, flush=True)


def summarize(src, panels, output_csv):
    rows = []
    for d in panels.split(","):
        for s in range(5):
            for j in range(3):
                idx = str(s) + "_" + str(j)
                r = load(Path(src) / d / (idx + ".json"))
                n = r["images"]
                assert r["match"] == idx and r["collection"] == d
                for k, z in r["visits"].items():
                    a, b = z["direct"], z["union_model"]
                    assert z["gain"] == b["positives"] - a["positives"]
                    assert (
                        a["empty"] == b["empty"] == min(n * int(k), n * 256 - r["positive_windows"])
                    )
                    v = dict(
                        panel=d,
                        match=idx,
                        photos=n,
                        allowance=int(k),
                        positive_windows=r["positive_windows"],
                        union_queries=z["unique"],
                        query_pct=100 * z["unique"] / (256 * n),
                        opened_photos=z["frames"],
                        gain=z["gain"],
                        gain_per_image=z["gain"] / n,
                    )
                    for tag, x in [("direct", a), ("paired", b)]:
                        v.update(
                            {tag + "_" + t: x[t] for t in sorted(x) if t not in ("path", "answers")}
                        )
                    rows.append(v)
    csvout(output_csv, rows)


def test():
    n = 0
    rng = np.random.default_rng(918749)
    for size in range(1, 10):
        for x in range(2**size):
            arr = (np.arange(size) * 0 + x) >> (np.arange(size)) & 1
            q = rng.permutation(size)
            for b in range(size + 1):
                seen = []

                def oracle(ids):
                    seen.extend(ids.tolist())
                    return arr[ids].astype(bool)

                ids, bits, k = take(q, oracle, b)
                ref = max(j for j in range(size + 1) if (1 - arr[q[:j]]).sum() <= b)
                assert k == ref and np.array_equal(ids, q[: min(size, k + 1)])
                assert np.array_equal(bits, arr[ids]) and seen == ids.tolist()
                n += 1
    grid = rng.integers(0, 380, (9, 256, 256)) == 0
    x = Windows(grid)(np.arange(9 * 256))
    y = grid.reshape(9, 16, 16, 16, 16).any((2, 4)).ravel()
    assert np.array_equal(x, y)
    print("window checks", n, flush=True)


if __name__ == "__main__":
    {"test": test, "run": run, "summarize": summarize}[sys.argv[1]](*sys.argv[2:])
