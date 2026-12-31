"""Post hoc comparisons of two starts-matched controls. Python 3.11+ and NumPy.
No retraining. Read only fixed public records and retain the original primary endpoints.
D = Direct, S = Shuffled, C = independent confidence terms on joint support,
P = Paired. All reported differences are percentage points.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

SOURCES = ("cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack")
FITS = [(s, i) for s in SOURCES for i in range(3)]
FIELD = ("bridge", "uk")
AUDIT = ("tunnel", "sz")
OTHER = ("concrete", "distress")
ARMS = {
    "D": ("common", "direct"),
    "S": ("common", "union_shuffle"),
    "C": ("mechanism", "union_self"),
    "P": ("common", "union"),
}
METRICS = ("r05", "r1", "r2", "whole_r", "photo_r", "ap16", "op_dice_macro")


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_archive(root, path):
    (expected,) = [x["sha256"] for x in rows(root / "archives.csv") if x["file"] == path.name]
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    return ZipFile(path)


def unique(items, by):
    out = {}
    for t in items:
        k = tuple(t[x] for x in by)
        assert k not in out
        out[k] = t
    return out


def write_csv(out, name, table):
    dest = out / (name + ".csv")
    with dest.open("w", newline="", encoding="utf8") as f:
        wr = csv.DictWriter(f, list(table[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(table)


def study_data(root):
    all_fits = {}
    for study, names in (("field", FIELD), ("follow", OTHER)):
        block = rows(root / "evidence" / study / "runs.csv")
        series = unique(
            [t for t in block if t["dataset"] in names and (t["scope"], t["arm"]) in ARMS.values()],
            ("dataset", "source", "seed", "scope", "arm"),
        )
        assert len(series) == len(names) * 15 * len(ARMS)
        for name in names:
            all_fits[name] = {
                (s, i): {a: series[(name, s, str(i)) + ids] for a, ids in ARMS.items()}
                for s, i in FITS
            }
    for start in FITS:
        for a in ARMS:
            assert len({data[start][a]["tensor"] for data in all_fits.values()}) == 1
    return all_fits


def summary(p, d, c, s):
    vec = [p - d, c - d, p - c, p - s]
    assert np.isfinite(vec).all()
    np.testing.assert_allclose(vec[0], vec[1] + vec[2], atol=1e-11, rtol=0)
    return dict(
        n=p.size,
        PD=float(vec[0].mean()),
        CD=float(vec[1].mean()),
        PC=float(vec[2].mean()),
        PS=float(vec[3].mean()),
        wins_D=int((p > d).sum()),
        wins_C=int((p > c).sum()),
        wins_S=int((p > s).sum()),
        wins_both=int(((p > d) & (p > c)).sum()),
        beats_D_loses_C=int(((p > d) & (p < c)).sum()),
        beats_C_loses_D=int(((p > c) & (p < d)).sum()),
        loses_both=int(((p < d) & (p < c)).sum()),
        ties=int(((p == d) | (p == c)).sum()),
    )


def vector(data, metric):
    return np.array([[100 * float(data[x][arm][metric]) for x in FITS] for arm in "PDCS"])


def field_rows(data):
    out, locations = [], []
    for dataset, dd in data.items():
        vals = vector(dd, "r1")
        for j, (src, seed) in enumerate(FITS):
            p, d, c, s = vals[:, j]
            locations.append(
                dict(
                    dataset=dataset,
                    source=src,
                    seed=seed,
                    P=p,
                    D=d,
                    C=c,
                    S=s,
                    PD=p - d,
                    PC=p - c,
                    CD=c - d,
                    PS=p - s,
                )
            )
        for metric in METRICS:
            out.append(dict(dataset=dataset, metric=metric, **summary(*vector(dd, metric))))
    full = np.stack([vector(data[name], "r1") for name in FIELD]).mean(0)
    out.append(dict(dataset="equal-survey average", metric="r1", **summary(*full)))
    for src in SOURCES:
        out.append(
            dict(
                dataset="omit " + src, metric="r1", **summary(*full[:, [s != src for s, i in FITS]])
            )
        )
    return out, locations


def comparison_table(root, data):
    keys = ("panel", "match", "test")
    dec = unique(rows(root / "audit_decisions/full.csv"), keys)
    chk = unique(rows(root / "audit_results/checked/full.csv"), keys)
    assert len(dec) == len(chk) == 180 and dec.keys() == chk.keys()
    comparisons = []
    points = []
    with ZipFile(root / "audit_decisions/ledger.zip") as led:
        for panel in AUDIT:
            seen = set()
            for src, seed in FITS:
                fit = f"{SOURCES.index(src)}_{seed}"
                rootpath = f"sealed/{panel}/{fit}/"
                rec = json.loads(led.read(rootpath + "result.json"))
                tests = [(panel, fit, k) for k in ("direct", "confidence", "shuffle")]
                dd, cc, ss = (dec[t] for t in tests)
                assert all(dec[t]["source"] == src and int(dec[t]["seed"]) == seed for t in tests)
                verified = [chk[t] for t in tests]
                for t in tests:
                    for column in (
                        "panel",
                        "match",
                        "test",
                        "valid",
                        "decision",
                        "queried",
                        "lo",
                        "hi",
                    ):
                        assert dec[t][column] == chk[t][column]
                # One common Paired ranking and one address draw, no fresh probe per control.
                pair_d, pair_c = (rec["comparisons"][k] for k in ("direct", "confidence"))
                assert pair_d["first"] == pair_c["first"] == fit + "_union"
                assert pair_d["probe"] == pair_c["probe"]
                seen.add(json.dumps(pair_d["probe"], sort_keys=True))
                n = int(dd["valid"])
                assert all(int(dec[t]["valid"]) == n for t in tests)
                state = rec["records"][pair_d["first"]]
                for arm, stem in [("P", "union"), ("C", "union_self"), ("D", "direct")]:
                    assert (
                        rec["records"][fit + "_" + stem]["tensor"]
                        == data["bridge"][src, seed][arm]["tensor"]
                    )
                prefix = state["known_neg"] + state["known_pos"]
                assert prefix > n / 100
                assert pair_d["with_probes"]["area"] == int(dd["queried"])
                assert pair_c["with_probes"]["area"] == int(cc["queried"])
                # Charge both queries. Their overlap contains the entire Paired prefix.
                ub = int(dd["queried"]) + int(cc["queried"]) - prefix
                assert max(int(dd["queried"]), int(cc["queried"])) <= ub <= n
                (p,) = set(float(v["r_first"]) for v in verified)
                d, c, s = (float(v["r_second"]) for v in verified)
                points.append(
                    dict(
                        dataset=panel,
                        source=src,
                        seed=seed,
                        P=p,
                        D=d,
                        C=c,
                        S=s,
                        PD=p - d,
                        PC=p - c,
                        CD=c - d,
                        PS=p - s,
                    )
                )
                for t, truth in zip(tests, [p - d, p - c, p - s]):
                    assert np.isclose(float(chk[t]["delta"]), truth, atol=1e-10, rtol=0)
                    assert float(dec[t]["lo"]) <= truth <= float(dec[t]["hi"])
                decision_d, decision_c = int(dd["decision"]), int(cc["decision"])
                answer = min(decision_d, decision_c)
                limit = min(float(dd["hi"]), float(cc["hi"]))
                assert min(p - d, p - c) <= limit
                if answer < 0:
                    assert limit < 0 and min(p - d, p - c) < 0
                if answer > 0:
                    assert min(p - d, p - c) > 0
                comparisons.append(
                    dict(
                        panel=panel,
                        source=src,
                        seed=seed,
                        match=fit,
                        decision_PD=decision_d,
                        decision_PC=decision_c,
                        both_test=answer,
                        upper_margin=limit,
                        area_PD=int(dd["queried"]),
                        area_PC=int(cc["queried"]),
                        shared_at_least=prefix,
                        N=n,
                        area_bound_pct=100 * ub / n,
                        PD=p - d,
                        PC=p - c,
                        actual_margin=min(p - d, p - c),
                    )
                )
            assert len(seen) == 1
    return comparisons, points


def retrospective(root):
    a = rows(root / "evidence/raw/past_common/runs.csv") + rows(
        root / "evidence/raw/past_mechanism/runs.csv"
    )
    records = unique(a, ("source", "target", "seed", "arm"))
    assert len(records) == 900
    table = []
    for target in (*SOURCES, "all"):
        keys = [
            (src, t, str(i))
            for src, i in FITS
            for t in SOURCES
            if src != t and t in (SOURCES if target == "all" else [target])
        ]
        z = np.array(
            [[float(records[k + (ARMS[arm][1],)]["r1"]) * 100 for k in keys] for arm in "PDCS"]
        )
        assert z.shape[1] == (60 if target == "all" else 12)
        table.append(dict(target=target, **summary(*z)))
    return table


def draws(root, datadir, data):
    with read_archive(root, datadir / "survey_scores.zip") as z:
        scores = np.empty((4, 2, 15, 10001))
        for k, arm in enumerate("PDCS"):
            scope, key = ARMS[arm]
            for i, name in enumerate(FIELD):
                for j, (s, seed) in enumerate(FITS):
                    stem = f"trial/{scope}/{name}/{SOURCES.index(s)}_{seed}_{key}"
                    meta = json.loads(z.read(stem + ".json"))
                    assert (meta["draws"], meta["seed_resample"], meta["groups"]) == (
                        10000,
                        918721 + i,
                        [975, 100][i],
                    )
                    with np.load(io.BytesIO(z.read(stem + ".npz")), allow_pickle=False) as vals:
                        scores[k, i, j] = vals["draws"] * 100
                    assert (
                        abs(scores[k, i, j, 0] - float(data[name][s, seed][arm]["r1"]) * 100) < 1e-8
                    )
        assert np.isfinite(scores).all()
    p, d, c, s = scores
    count = ((p > d) & (p > c)).sum((0, 1))
    t = dict(
        wins_both=int(count[0]),
        n=30,
        frequency=np.bincount(count[1:], minlength=31).tolist(),
        middle_95=np.percentile(count[1:], [2.5, 97.5]).tolist(),
    )
    for k, v in [("PD", p - d), ("PS", p - s), ("CD", c - d), ("PC", p - c)]:
        vals = v.mean((0, 1))
        t[k] = dict(
            point=vals[0],
            interval95=np.percentile(vals[1:], [2.5, 97.5]).tolist(),
            interval975=np.percentile(vals[1:], [1.25, 98.75]).tolist(),
        )
        # Apply the existing shared index schedules to every contrast, including PC.
        for vary in [False, True]:
            rng = np.random.default_rng(9187298 + int(vary))
            take = rng.integers(0, 5, size=(5, 1, 10000)) if vary else np.arange(5)[:, None, None]
            seed = rng.integers(0, 3, size=(5, 3, 10000))
            dat = v.mean(0).reshape(5, 3, 10001)
            z = dat[take, seed, np.arange(1, 10001)].mean((0, 1))
            key = "sources_and_seeds" if vary else "seeds_within_source"
            t[k][key] = np.percentile(z, [1.25, 98.75]).tolist()
            t[k][key + "_95"] = np.percentile(z, [2.5, 97.5]).tolist()
            if k in ("PD", "PS"):
                arm = "direct" if k == "PD" else "union_shuffle"
                check = json.loads((root / "evidence/groups/checks.json").read_bytes())[
                    "photo_" + arm
                ][key]
                np.testing.assert_allclose(check["bounds"], t[k][key], rtol=0, atol=2e-10)
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--archives", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.study
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    data = study_data(root)
    table, locs = field_rows(data)
    cert, other = comparison_table(root, data)
    for panel in AUDIT:
        vals = [[a[k] for a in other if a["dataset"] == panel] for k in "PDCS"]
        table.append(dict(dataset=panel, metric="r1", **summary(*np.array(vals))))
    write_csv(out, "settings", table)
    write_csv(out, "matched", locs + other)
    write_csv(out, "paired_checks", cert)
    write_csv(out, "earlier", retrospective(root))
    print("Restricted upper limit on joint area (%)", max(x["area_bound_pct"] for x in cert))
    print(
        "Both beaten, observations and comparisons",
        sum(x["both_test"] == 1 for x in cert),
        len(cert),
    )
    print("Earlier wins", retrospective(root)[-1])
    if args.archives:
        t = draws(root, args.archives, data)
        (out / "photographs.json").write_text(
            json.dumps(t, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        print(t)


if __name__ == "__main__":
    main()
