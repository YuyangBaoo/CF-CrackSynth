"""Replay the two registered contrasts using only the model and aggregate numerical records.
Values on disk are proportions. Print percentage-point differences only at display time.
"""

import numpy as np
import json, csv, sys, hashlib
from pathlib import Path


def digest(f):
    with Path(f).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def load(f):
    return json.loads(Path(f).read_bytes())


def verify(f, h):
    assert digest(f) == h, f


def check_one(folder, key, entry, record, domain, seed, draws):
    f = folder / (key + ".json")
    r = load(f)
    m = r["model"]
    assert m["collection"] == domain and m["scope"] == "common"
    assert all(m[k] == v for k, v in entry.items())
    assert r["identity"] == record["test"][domain]["manifest"] and r["seed_resample"] == seed
    assert r["draws"] == draws and r["groups"] >= 2
    path = f.with_suffix(".npz")
    verify(path, r["rows_sha256"])
    with np.load(path, allow_pickle=False) as d:
        boot = d["draws"]
        assert boot.shape == (draws + 1,)
        assert np.sum(np.isfinite(boot[1:])) == r["usable"]
        p, n = int(d["pos"].sum()), int(d["neg"].sum())
        assert p == r["P"] and n == r["N"]
        assert abs(d["roc_tp"].sum() / p - boot[0]) < 1.0e-10
        assert abs(d["roc_fp"].sum() / n - 0.01) < 1.0e-10
        sig = hashlib.sha256(np.stack([d[k] for k in ("pos", "neg")]).tobytes()).hexdigest()
        for term in ("tp", "fp"):
            for kind in ("whole", "tie"):
                field = term if kind == "whole" else "tied_" + ("p" if term == "tp" else "n")
                assert d[kind + "_" + term].sum() == r["cuts"]["0.01"][field]
    v = r["cuts"]["0.01"]
    assert boot[0] == v["r"]
    assert 0 <= v["alpha"] <= 1 and v["whole_fpr"] <= 0.01
    assert abs(v["prec"] - boot[0] * p / (boot[0] * p + 0.01 * n)) < 1.0e-10
    return boot, (sig, r["groups"], p, n), r


def conclude(bloc, design):
    # axes = domain, arm, start domain, seed, point plus resamples
    assert bloc.shape == (2, 3, 5, 3, design["resamples"] + 1)
    assert np.isfinite(bloc[..., 0]).all()
    idx = np.isfinite(bloc[..., 1:]).all((0, 1, 2, 3))
    assert np.all((bloc[..., 0] >= 0) & (bloc[..., 0] <= 1))
    assert np.all((bloc[..., 1:][..., idx] >= 0) & (bloc[..., 1:][..., idx] <= 1))
    valid = int(idx.sum())
    arms = design["arms"]
    out = dict(
        usable=valid,
        conditional_on="fitted models and the two domains",
        mean=dict(zip(arms, bloc[..., 0].mean((0, 2, 3)).tolist())),
        contrast={},
    )
    sep = bloc[..., 0].mean((2, 3))
    out["by_domain"] = {k: dict(zip(arms, row.tolist())) for k, row in zip(design["domains"], sep)}
    decisions = []
    sizes = []
    for other, weights in zip(arms[1:], design["contrast_weights"], strict=True):
        j = arms.index(other)
        pair = bloc[:, 0] - bloc[:, j]
        est = pair[..., 0]
        delta = pair.mean((0, 1, 2))
        direct = (
            np.einsum("daisr,a->r", bloc, np.array(weights, dtype=np.float64), optimize=False) / 30
        )
        assert np.allclose(direct[1:][idx], delta[1:][idx], rtol=0, atol=1e-12)
        assert abs(delta[0] - (out["mean"]["union"] - out["mean"][other])) < 1.0e-12
        bounds = (
            np.quantile(delta[1:][idx], design["bootstrap_percentiles"], method="linear")
            if valid
            else [None, None]
        )
        decisions.append(
            bool(
                valid >= design["minimum"] and bounds[0] > design["require_both_lower_limits_above"]
            )
        )
        sizes.append(bool(delta[0] > design["material_point_differences_above"]))
        dmean = est.mean((1, 2))
        out["contrast"][other] = dict(
            point=float(delta[0]),
            limits=list(bounds),
            domain=dmean.tolist(),
            start=est.mean((0, 2)).tolist(),
            seed=est.mean((0, 1)).tolist(),
            within_domain_seed=est.mean(1).tolist(),
            within_domain_source=est.mean(2).tolist(),
            all=est.tolist(),
            sources_won=int((est.mean((0, 2)) > 0).sum()),
            positive_fits=int((est > 0).sum()),
            drop_one_source=[float(np.delete(est, k, axis=1).mean()) for k in range(5)],
            min_seed=float(np.min(est.mean((0, 1)))),
            both_domains_positive=bool((dmean > 0).all()),
            passed=decisions[-1],
        )
    out["clears_criterion_given_complete_rosters"] = all(decisions)
    out["above_size_threshold"] = all(sizes)
    return out


def run(root, snap, path, dest):
    design = load(snap / "lock.json")
    record = load(path)
    verify(snap / "lock.json", record["lock"])
    verify(snap / "models.json", record["models"])
    assert record["models"] == design["models_sha256"]
    v = load(snap / "models.json")["common"]
    spec = design["primary"]
    scores = np.empty((2, 3, 5, 3, spec["resamples"] + 1))
    refs = {}
    for d, (domain, seed) in enumerate(zip(spec["domains"], spec["streams"], strict=True)):
        folder = root / "common" / domain
        for a, arm in enumerate(spec["arms"]):
            for i in range(5):
                for j in range(3):
                    key = f"{i}_{j}_{arm}"
                    b, sig, rec = check_one(
                        folder, key, v[key], record, domain, seed, spec["resamples"]
                    )
                    assert refs.setdefault(domain, sig) == sig and rec["model"]["locked"] == digest(
                        path
                    )
                    scores[d, a, i, j] = b
    out = conclude(scores, spec)
    out["identities"] = refs
    out["protocol"] = record["lock"]
    out["scoring"] = digest(path)
    out["full_rosters"] = all(
        record["test"][code].get("full_provider_roster") == n
        for code, n in [("bridge", 975), ("uk", 100)]
    )
    out["criterion"] = out["full_rosters"] and out["clears_criterion_given_complete_rosters"]
    audit = json.dumps(out, sort_keys=True, allow_nan=False, indent=1)
    if dest.exists():
        assert load(dest) == json.loads(audit)
    else:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            f.write(audit + "\n")
    print(
        "Results",
        out["criterion"],
        "size",
        out["above_size_threshold"],
        "replicates",
        out["usable"],
    )
    for block in ["mean", "by_domain"]:
        print(block, out[block])
    for k, a in out["contrast"].items():
        print(
            k,
            "pp",
            np.round(np.asarray([a["point"]] + a["limits"] + a["domain"] + a["seed"]) * 100, 4),
        )
    return out


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
