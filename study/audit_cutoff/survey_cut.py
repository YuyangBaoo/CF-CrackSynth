"""Whole thresholds using only the counts paid for in a paired audit.
A separately reported secondary analysis. All score and disclosed-label
identities must agree with the sealed comparison, including the last tie.
"""

from pathlib import Path
import numpy as np
import sys
from one_identity import digest, load, save
from survey_run import roster, models, grid_and_area, output, Disclose
from rank_envelope import prefix, Curve, signature
from field_stats import arrayhash
from survey_verify import csvout


def at(path, c, j, N):
    # The grid score for the last accepted complete level. Use >= in deployment.
    cuts = path
    f, p = int(c.n[j]), int(c.p[j])
    return dict(
        threshold=None if j == 0 else float(cuts[j - 1]),
        flagged=p + f,
        fp=f,
        tp=p,
        next_score=float(cuts[j]) if j < len(cuts) else None,
        next_false=int(c.n[j + 1]) if j < len(cuts) else None,
    )


def rules(path, c, N, comparison):
    marks = np.r_[np.flatnonzero(path.scores[:-1] != path.scores[1:]), len(path.ids) - 1]
    cuts = path.scores[marks]
    assert len(cuts) == len(c.n) - 1
    band = comparison["bounds"]["shared"]
    bare = comparison["bounds"]["bare"]
    if band is None:
        band = bare
    L, U = band["negative_min"], band["negative_max"]
    J = int(np.searchsorted(c.n, L // 100, side="right")) - 1
    k = int(np.searchsorted(c.n + c.p, N // 100, side="right")) - 1
    v = int(np.searchsorted(c.n + c.p, L // 100, side="right")) - 1
    b = int(np.searchsorted(c.n, bare["negative_min"] // 100, side="right")) - 1
    out = {
        n: at(cuts, c, t, N)
        for n, t in [("verified", J), ("area", k), ("quota_area", v), ("bare", b)]
    }
    p = out["verified"]["tp"]
    assert (
        J >= v
        and J >= b
        and 100 * out["verified"]["fp"] <= L
        and 100 * out["quota_area"]["flagged"] <= L
    )
    assert out["verified"]["next_false"] is None or out["verified"]["next_false"] * 100 > L
    assert 0 <= p <= N - U
    return dict(
        negative_min=L,
        negative_max=U,
        lower_recall=p / (N - L),
        possible_regret=float((c.exact(U) - p) / (N - U)),
        policies=out,
    )


def run(d, folder, base, receipt=None, ids="01234", seeds="012"):
    import anchors

    anchors.setup(0)
    dest = Path(base) / d
    dest.mkdir(exist_ok=True, parents=True)
    src, m, old, lock = roster(d, receipt)
    table = models(d, old, lock, ["union", "direct"])
    grid, t = grid_and_area(src, m, d)
    N = int(t.sum(dtype=np.int64))
    for i in ids:
        for j in seeds:
            key = i + "_" + j
            path = Path(folder) / d / key / "result.json"
            info = load(path)
            cmp = info["comparisons"]["direct"]
            assert info["panel"]["manifest"] == m and N == cmp["N"]
            selected = "union" if cmp["bounds"]["direction"] == 1 else "direct"
            f = dest / (key + ".json")
            if f.exists():
                assert load(f)["receipt"] == digest(path)
                continue
            row = dict(
                match=key,
                receipt=digest(path),
                collection=d,
                adopt=selected,
                pixel_cost=cmp["with_probes"]["area"],
                N=N,
                results={},
            )
            for arm in ("union", "direct"):
                k = key + "_" + arm
                scope, p, state = table[k]
                rec = info["records"][k]
                assert rec["tensor"] == state["tensor"] and rec["scope"] == scope
                raw = output(k, state, p, grid)
                assert arrayhash(raw) == rec["scores"]
                oracle = Disclose(src)
                x = prefix(raw, t, oracle)
                assert len(x.ids) == oracle.draws == rec["prefix_cells"]
                assert (
                    signature(x.hits) == rec["exposed"] and signature(x.ids) == rec["redacted_ids"]
                )
                result = rules(x, Curve.build(x), N, cmp)
                assert result["policies"]["area"]["tp"] == rec["fixed_area_hit"]
                assert result["policies"]["area"]["fp"] == rec["fixed_area_false"]
                row["results"][arm] = result
                del x, raw
            save(f, row)
            print("completed", d, key, flush=True)


def summarize(registered, findings, truth, out):
    ref = load(truth)
    if "all" in ref:
        ref = ref["all"]
    rows = []
    for d, values in ref.items():
        for s in range(5):
            for j in range(3):
                k = f"{s}_{j}"
                r = load(Path(findings) / d / (k + ".json"))
                receipt = Path(registered) / d / k / "result.json"
                assert digest(receipt) == r["receipt"]
                for a, report in r["results"].items():
                    v = values[k + "_" + a]
                    P, B = v["P"], v["N"]
                    assert B + P == r["N"]
                    oracle = v["cuts"]["0.01"]["r"]
                    ok = report["negative_min"] <= B <= report["negative_max"]
                    for pol, u in report["policies"].items():
                        tp, fp = u["tp"], u["fp"]
                        if pol == "verified" and ok:
                            assert 100 * fp <= B
                            assert tp / P >= report["lower_recall"] - 2e-14
                            assert -2e-11 <= oracle - tp / P <= report["possible_regret"] + 2e-11
                        rows.append(
                            dict(
                                panel=d,
                                match=k,
                                arm=a,
                                chosen=int(a == r["adopt"]),
                                policy=pol,
                                covered=int(ok),
                                cost_pct=100 * r["pixel_cost"] / r["N"],
                                fpr=100 * fp / B,
                                recall=100 * tp / P,
                                precision=100 * tp / (tp + fp) if tp + fp else None,
                                flagged=tp + fp,
                                diff=100 * (oracle - tp / P),
                                oracle=100 * oracle,
                                over=int(100 * fp > B),
                                worst_gap=100 * report["possible_regret"]
                                if pol == "verified"
                                else None,
                            )
                        )
    csvout(out, rows)


if __name__ == "__main__":
    {"seal": run, "audit": summarize}[sys.argv[1]](*sys.argv[2:])
