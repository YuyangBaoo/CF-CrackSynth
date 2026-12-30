"""Recompute the halo sensitivity tables and validate all original controls.

Uses only the Python standard library, the released study tables and records.
All percentages are scaled by 100 except the cutoff. Reported contrasts are
differences of rates in percentage points (first minus second). This is a
retrospective sensitivity analysis, not a fresh independent test.
"""

import argparse
import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from halo_fit import ARMS, ORIGINAL, PILOT, design, sha

HERE = Path(__file__).resolve().parent
GROUPS = ("cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack")
CASES = {
    "cracktree260": 52,
    "crack500": 1124,
    "crackls315": 64,
    "cfd": 25,
    "s2ds_crack": 93,
}
LABELS = dict(v6_unlinked="Insert", v6="Paired", within="Within", support="Support")
METRICS = (
    "R1",
    "P1",
    "AP",
    "R05",
    "R2",
    "Dice",
    "clDice",
    "BF1",
    "FPR",
    "cutoff",
)
PLAN = (("Support", "Paired"), ("Paired", "Insert"), ("Paired", "Within"))


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def datum(obj, arm, seed, target):
    checks = obj["training"]
    assert checks["seed"] == seed and checks["arm"] == arm and checks["cap"] == 64
    assert (checks["lr"], checks["updates"], checks["batch"]) == (0.00005, 100, 8)
    assert re.fullmatch("[0-9a-f]{64}", checks["sha256"])
    assert checks["bn_buffers"] == 90 and math.isfinite(checks["loss"])
    s = obj["score"]
    op = obj["operating"]
    q = obj["cal"]
    shape = obj["structure"]
    n = CASES[target]
    assert s["npos"] + s["nneg"] == 65536 * n
    assert n == obj["n"] == op["n"]
    assert op["tp"] + op["fn"] == s["npos"]
    assert op["predicted"] == op["tp"] + op["fp"]
    assert abs(op["recall"] - op["tp"] / s["npos"]) < 1.0e-10
    assert abs(op["fpr"] - op["fp"] / s["nneg"]) < 1.0e-10
    assert abs(shape["dice"] - op["dice_macro"]) < 1.0e-10
    curve = {float(k): v for k, v in q["curve"].items()}
    assert len(curve) == 17 and sorted(curve) == [
        round(i * 0.05, 2) for i in range(2, 19)
    ]
    assert q["threshold"] == op["threshold"] == min(curve, key=lambda k: (-curve[k], k))
    assert all(0.0 <= v <= 1.0 for v in curve.values())
    budgets = s["budgets"]
    assert set(budgets) == {"0.005", "0.01", "0.02"}
    ranks = []
    for cut in ("0.005", "0.01", "0.02"):
        a = budgets[cut]
        assert a["achieved_fpr"] <= float(cut) + 1.0e-12
        assert a["feasible_recall"] <= a["recall"] + 1.0e-12
        hits = a["recall"] * s["npos"]
        flagged = hits + float(cut) * s["nneg"]
        assert abs(hits / flagged - a["precision"]) < 1.0e-9
        ranks.append(a["recall"])
    assert sorted(ranks) == ranks
    values = [
        ranks[1],
        budgets["0.01"]["precision"],
        s["ap"],
        ranks[0],
        ranks[2],
        shape["dice"],
        shape["cldice"],
        shape["bf1"],
        op["fpr"],
        op["threshold"],
    ]
    assert all(0.0 <= v <= 1.0 for v in values)
    return dict(zip(METRICS, values, strict=True))


def load(records, read_bytes, pilot_only=False):
    def grab(path):
        return json.loads(read_bytes(path))

    def digest(path):
        return hashlib.sha256(read_bytes(path)).hexdigest()

    key = digest("design.json")
    assert grab("design.json") == design()
    assert sha(records / "link_control.py") == ORIGINAL
    first = grab("pilot.json")
    completed = first if pilot_only else grab("run.json")
    assert first["plan"] == completed["plan"] == key
    assert first["files"].items() <= completed["files"].items()
    assert list(first["files"]) == ["fits/crackls315_to_cfd/0.json"]
    assert first["utc"] <= completed["utc"]
    with (records / "analysis/links/model.csv").open(
        encoding="utf-8-sig", newline=""
    ) as f:
        reference = {
            (r["source"], r["target"], int(r["seed"]), r["arm"]): r
            for r in csv.DictReader(f)
            if r["branch"] == "A" and r["arm"] in ARMS
        }
    assert len(reference) == 240
    checkpoints = (records / "links/A").is_dir()
    print(
        "Reference checks:",
        "archived run files and study table" if checkpoints else "study table",
    )
    values = {}
    geo = {}
    ids = set()
    seen = set()
    for src in GROUPS:
        for tgt in GROUPS:
            if src == tgt:
                continue
            for seed in range(3):
                ix = (src, tgt, seed)
                if pilot_only and ix != PILOT:
                    continue
                path = f"{src}_to_{tgt}/{seed}.json"
                fp = "fits/" + path
                assert completed["files"][fp] == digest(fp)
                seen.add(fp)
                a = read(records / "links/A" / path) if checkpoints else None
                b = grab(fp)
                assert (b["source"], b["target"], b["seed"]) == ix
                assert b["pilot"] == (ix == PILOT) and b["plan"] == key
                assert b["started"] <= b["cutoff"] <= b["finished"] <= completed["utc"]
                assert (
                    (b["finished"] <= first["utc"])
                    if ix == PILOT
                    else (b["started"] >= first["utc"])
                )
                if checkpoints:
                    assert all(
                        a[k] == b[k]
                        for k in ["source", "target", "bank", "anchor", "seed"]
                    )
                    assert (
                        b["bank"]
                        == read(records / "models/A" / f"{src}_to_{tgt}" / "rank.json")[
                            "digest"
                        ]
                    )
                assert set(b["records"]) == set(b["controls"]) == set(ARMS)
                g = b["geometry"]
                assert geo.setdefault((src, tgt), g) == g
                assert 0 <= g["changed"] <= g["halo"] and 0 <= g["pairs_changed"] <= 64
                for k in ARMS:
                    v = b["records"][k]
                    r = reference[src, tgt, seed, k]
                    assert r["model"] == b["controls"][k] and r["bank"] == b["bank"]
                    vals = {
                        q: float(r[q.lower() if q != "cutoff" else "threshold"])
                        for q in METRICS
                    }
                    if checkpoints:
                        u = a["records"][k]
                        assert u["training"]["sha256"] == b["controls"][k]
                        assert u["cal"]["uid_digest"] == v["cal"]["uid_digest"]
                        assert all(
                            u["score"][y] == v["score"][y] for y in ("npos", "nneg")
                        )
                        for x, value in datum(u, k, seed, tgt).items():
                            assert abs(vals[x] - value) < 1.0e-12, (
                                x,
                                k,
                                vals[x],
                                value,
                            )
                    for th in [r["model"], v["training"]["sha256"]]:
                        assert th not in ids
                        ids.add(th)
                    values[ix, "negative", LABELS[k]] = vals
                    values[ix, "ignored", LABELS[k]] = datum(v, k, seed, tgt)
    assert seen == set(completed["files"])
    assert len(values) == len(ids) == (8 if pilot_only else 480)
    return values, geo


def contrasts(values, geo):
    raw = []
    for (ix, mode, name), scores in values.items():
        s, t, k = ix
        raw.append(
            dict(
                source=s,
                target=t,
                seed=k,
                halo=mode,
                method=name,
                **{
                    key: f"{v * 100:.8f}" if key != "cutoff" else f"{v:.2f}"
                    for key, v in scores.items()
                },
            )
        )
    coverage = [dict(source=s, target=t, pairs=64, **g) for (s, t), g in geo.items()]
    groups = []
    index = sorted({ix for ix, _, _ in values})
    for key, seq in [("all", index)] + [
        (t, [ix for ix in index if ix[1] == t]) for t in GROUPS
    ]:
        assert len(seq) == (60 if key == "all" else 12)
        for mode in ["negative", "ignored"]:
            for name in LABELS.values():
                scored = [values[ix, mode, name] for ix in seq]
                groups.append(
                    dict(
                        target=key,
                        halo=mode,
                        method=name,
                        runs=len(seq),
                        **{
                            k: f"{100 * mean(row[k] for row in scored):.8f}"
                            for k in METRICS[:-1]
                        },
                    )
                )
    change = []
    for mode in ["negative", "ignored", "ignored_minus_negative"]:
        for a, b in PLAN:

            def delta(ix, metric):
                def difference(k):
                    return values[ix, k, a][metric] - values[ix, k, b][metric]

                if mode == "ignored_minus_negative":
                    return difference("ignored") - difference("negative")
                return difference(mode)

            by_route = {
                (s, t): mean(delta((s, t, i), "R1") for i in range(3)) for s, t in geo
            }
            by_seed = [
                mean(delta(ix, "R1") for ix in index if ix[2] == j) for j in range(3)
            ]
            leave = [
                mean(delta(ix, "R1") for ix in index if ix[1] != t) for t in GROUPS
            ]
            assert abs(mean(by_seed) - mean(by_route.values())) < 1.0e-12
            item = dict(
                halo=mode,
                first=a,
                second=b,
                **{
                    k: f"{100 * mean(delta(ix, k) for ix in index):.8f}"
                    for k in METRICS[:-1]
                },
                transfers_up=sum(x > 0 for x in by_route.values()),
                transfers_down=sum(x < 0 for x in by_route.values()),
                omit_target_min=f"{100 * min(leave):.8f}",
                omit_target_max=f"{100 * max(leave):.8f}",
                **{f"seed_{i}": f"{100 * by_seed[i]:.8f}" for i in range(3)},
            )
            change.append(item)
    return dict(by_run=raw, coverage=coverage, means=groups, contrasts=change)


def check(args):
    root = args.fits
    if root.is_dir():
        values, geo = load(
            args.records, lambda p: (root / p).read_bytes(), args.pilot_only
        )
    else:
        with ZipFile(root) as f:
            entries = f.namelist()
            assert len(entries) == len(set(entries)) == 63
            assert all(
                re.fullmatch(r"(design|pilot|run|fits/[a-z0-9_]+/[012])\.json", k)
                for k in entries
            )
            assert f.testzip() is None
            values, geo = load(args.records, f.read, args.pilot_only)
    print(
        len(values) // 2,
        "new runs verified against",
        len(values) // 2,
        "archived fits.",
    )
    if args.pilot_only:
        return
    summary = contrasts(values, geo)
    for name, rows in summary.items():
        f = io.StringIO(newline="")
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
        out = args.tables / (name + ".csv")
        if args.write and not out.exists():
            with out.open("x", encoding="utf-8", newline="") as t:
                t.write(f.getvalue())
        assert out.read_text(encoding="utf-8") == f.getvalue(), out
    for item in summary["contrasts"]:
        print(item["halo"], item["first"], item["second"], item["R1"], item["AP"])
    print("All four sensitivity tables agree.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("records", type=Path)
    cli.add_argument("--fits", type=Path, default=HERE / "fits.zip")
    cli.add_argument("--tables", type=Path, default=HERE)
    cli.add_argument(
        "--write",
        action="store_true",
        help="Create missing tables without overwriting files.",
    )
    cli.add_argument("--pilot-only", action="store_true")
    check(cli.parse_args())
