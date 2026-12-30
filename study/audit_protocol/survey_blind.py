"""Before the reference audit, see labels only through the declared query interface.
The block decision uses an independent interface restricted to 'inspect' images.
The per-pair charge includes probe cells. The union is diagnostic, not a per-pair cost.
"""

from pathlib import Path
import time, sys
import numpy as np
from survey_run import (
    Disclose,
    roster,
    grid_and_area,
    models,
    output,
    reach,
    partial_rank,
    compare,
    STREAM,
    CONTRASTS,
)
from survey_pair import get_probes, burden
from rank_envelope import Cells, signature
from one_identity import save, digest, load
from field_engine import checked
from field_stats import arrayhash


class Filtered:
    def __init__(self, folder, ix):
        self.oracle = Disclose(folder)
        self.ix = np.asarray(ix, np.int32)

    def __call__(self, q):
        assert len(q) and q.min() >= 0 and q.max() < len(self.ix) * 65536
        return self.oracle(self.ix[q // 65536] * 65536 + q % 65536)


def selection(folder):
    h = load(folder / "manifest.json")
    idx = np.array([r["source"]["fold"] == "inspect" for r in h["rows"]])
    keep = np.flatnonzero(idx).astype(np.int32)
    hold = np.flatnonzero(~idx).astype(np.int32)
    groups = np.array(h["groups"])
    assert len(keep) > 0 and len(hold) > 0 and set(groups[keep]).isdisjoint(groups[hold])
    return keep, hold


def pr(folder, t, d, ix):
    seed = STREAM[d] + 100
    oracle = Filtered(folder, ix)
    with np.load(folder / "inspect.npz", allow_pickle=False) as v:
        assert int(v["seed"]) == seed
        addr = dict(ids=v["ids"], labels=v["labels"])
    pair = get_probes(t, oracle, seed, 2048, addr)
    assert len(pair[0].ids) == oracle.oracle.draws
    return pair


def union(cells, totals):
    # Simple occupancy bitmap in grid units. No new oracle calls.
    ids = np.flatnonzero(cells)
    a = totals.reshape(-1)[ids]
    nt = len(totals)
    k = burden(Cells(ids, a, np.zeros_like(a)), int(totals.sum(dtype=np.int64)), nt)
    del k["known_pos"], k["known_neg"]
    return k


def run(out, d, sha, subset="01234", seeds="012", names=None):
    import anchors

    anchors.setup(0)
    folder, m, old, book = roster(d, sha)
    agreed = checked(Path("audit_inputs") / "record.json", sha)["test"][d]
    assert m == agreed["manifest"]
    for i, v in agreed["reference"].items():
        assert digest(folder / i) == v
    kinds = list(CONTRASTS) if names is None else list(names)
    arms = sorted({arm for k in kinds for arm in CONTRASTS[k]})
    first = CONTRASTS["direct"]
    assert "direct" in kinds
    mapping = models(d, old, book, arms)
    grid, t = grid_and_area(folder, m, d)
    keep, hold = selection(folder)
    small = t[keep]
    trial = reach(d, folder, t)
    early = pr(folder, small, d, keep)
    assert len(keep) == agreed["inspect"]
    sizes = [int(x.sum(dtype=np.int64)) for x in (t, small)]
    all_queries = np.zeros(t.size, bool)
    two_queries = np.zeros(t.size, bool)
    partial_queries = np.zeros(small.size, bool)
    two_queries[trial[0].ids] = True
    all_queries[trial[0].ids] = True
    partial_queries[early[0].ids] = True
    root = Path(out) / d
    root.mkdir(exist_ok=True, parents=True)
    panel = {
        "collection": d,
        "samples": len(t),
        "mass": signature(t),
        "manifest": m,
        "processed": arrayhash(grid),
        "population": sizes[0],
        "sample": trial[1],
        "routines": {
            k: digest(k)
            for k in ("survey_run.py", "survey_pair.py", "rank_envelope.py", "survey_blind.py")
        },
    }
    sub = {
        "n": len(keep),
        "deferred": len(hold),
        "selected": signature(keep),
        "held": signature(hold),
        "population": sizes[1],
        "mass": signature(small),
        "sample": early[1],
    }
    for a in subset:
        for b in seeds:
            start = time.perf_counter()
            ident = a + "_" + b
            dest = root / ident
            dest.mkdir()
            before = dest / "inspect"
            before.mkdir()
            full = {}
            part = {}
            for arm in arms:
                key = ident + "_" + arm
                scope, path, state = mapping[key]
                raw = output(key, state, path, grid)
                info = dict(
                    tensor=state["tensor"],
                    scope=scope,
                    scores=arrayhash(raw),
                    source=state["source"],
                    seed=state["seed"],
                    arm=arm,
                )
                if arm in first:
                    trimmed = raw[keep]
                    req = Filtered(folder, keep)
                    part[arm] = partial_rank(
                        trimmed, small, req, dict(info, scores=arrayhash(trimmed)), key, before
                    )
                    assert req.oracle.draws == len(part[arm][0].ids)
                    partial_queries[part[arm][0].ids] = True
                    del trimmed
                req = Disclose(folder)
                full[arm] = partial_rank(raw, t, req, info, key, dest)
                assert req.draws == len(full[arm][0].ids)
                del raw
                all_queries[full[arm][0].ids] = True
                if arm in first:
                    two_queries[full[arm][0].ids] = True
                print("done", d, key, req.draws, flush=True)
            comparisons = {
                k: compare(full[x], full[y], trial, sizes[0], len(t), 0.025)
                for k, (x, y) in CONTRASTS.items()
                if k in kinds
            }
            see = compare(part[first[0]], part[first[1]], early, sizes[1], len(small), 0.025)

            def records(items):
                return {z[2]["key"]: z[2] for z in items.values()}

            save(
                before / "result.json",
                dict(
                    panel=dict(
                        panel,
                        samples=len(small),
                        mass=sub["mass"],
                        population=sizes[1],
                        sample=early[1],
                    ),
                    match=ident,
                    comparisons={"direct": see},
                    records=records(part),
                    partition=sub,
                ),
            )
            save(
                dest / "result.json",
                dict(panel=panel, match=ident, comparisons=comparisons, records=records(full)),
            )
            del part, full
            print("sealed", d, ident, round(time.perf_counter() - start, 2), flush=True)
    save(
        root / "cumulative.json",
        dict(
            panel=panel,
            partition=sub,
            sources=subset,
            seeds=seeds,
            names=kinds,
            primary=union(two_queries, t),
            all=union(all_queries, t),
            inspect=union(partial_queries, small),
        ),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
