"""Identity, operating point and matched-budget audit for the exposed domains.
Works on stored scores only. Every absolute performance and contrast is conditional on these data.
"""

import json, csv, sys, math, hashlib, itertools, io, zipfile
from pathlib import Path
from collections import Counter
import numpy as np

D = ["cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack"]
ORDER = [f"{a}{b}" for a in range(5) for b in range(5) if a != b]
P = ["union", "direct", "union_shuffle"]
A = P + ["source", "H", "v6_unlinked", "v6", "st", "replay", "direct_screened"]


def sha(s):
    return hashlib.sha256(s).hexdigest()


def hashfile(f):
    with Path(f).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def load(f):
    return json.loads(Path(f).read_bytes())


def save(out, row):
    s = json.dumps(row, sort_keys=True, indent=1, allow_nan=False, default=lambda x: x.item())
    if out.exists():
        assert json.loads(s) == load(out)
    else:
        with out.open("x", encoding="utf-8", newline="\n") as f:
            f.write(s + "\n")


def close(a, b):
    if a is None or b is None:
        assert a == b, (a, b)
    else:
        assert abs(float(a) - float(b)) < 2e-9, (a, b)


def div(a, b):
    return float(a / b) if b else None


def savecsv(f, rows):
    assert rows and all(list(r) == list(rows[0]) for r in rows)
    b = io.StringIO()
    w = csv.DictWriter(b, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    stream = b.getvalue().encode()
    if f.exists():
        assert stream == f.read_bytes()
    else:
        with f.open("xb") as h:
            h.write(stream)


def verify(record, key, boot):
    r = record
    st, seed, arm = key.split("_", 2)
    assert (D[int(st[0])], D[int(st[1])], int(seed), arm) == (
        r["source"],
        r["target"],
        r["seed"],
        r["arm"],
    )
    val = r["source_val"]
    t = min(float(k) for k, v in val["curve"].items() if v == max(val["curve"].values()))
    assert t == r["op"] == r["operating"]["threshold"]
    if "fit" in r and "sha256" in r["fit"]:
        assert r["state"] == r["fit"]["sha256"]
    if "anchor" in r and arm in ("source", "source_raw"):
        assert r["state"] == r["anchor"]
    n = r["operating"]["n"]
    y = r["score"]["npos"]
    b = r["score"]["nneg"]
    assert n * 65536 == y + b
    obs = np.asarray([k[:3] for k in r["images"]], dtype=np.int64)
    assert obs.shape == (n, 3)
    pred, gt, hit = (int(j) for j in obs.sum(0))
    op = r["operating"]
    assert (
        gt == y
        and pred == op["predicted"]
        and hit == op["tp"]
        and op["fp"] == pred - hit
        and op["fn"] == gt - hit
    )
    for k, x in [
        ("precision", div(hit, pred)),
        ("recall", div(hit, y)),
        ("fpr", div(pred - hit, b)),
        ("dice_micro", div(2 * hit, pred + y)),
    ]:
        close(x, op[k])
    for j, k in enumerate(["dice", "cldice", "bf1"], 3):
        vals = [a[j] for a in r["images"] if a[j] is not None]
        assert len(vals) == r["structure"]["n_" + k]
        close(float(np.mean(vals)) if vals else None, r["structure"][k])
    close(op["dice_macro"], r["structure"]["dice"])
    cut = r["score"]["budgets"]["0.01"]
    eq = np.asarray(r["equal_budget"], np.int64)
    assert eq.shape == (n, 5) and np.all(eq[:, 4] == obs[:, 1])
    h, u, p, q, _ = eq.sum(0)
    frac = cut["tie_fraction"]
    assert 0 <= frac <= 1 and u <= 0.01 * b
    close(h / y, cut["feasible_recall"])
    close(u / b, cut["achieved_fpr"])
    close((h + p * frac) / y, cut["recall"])
    close((u + q * frac) / b, 0.01)
    close(div(h + p * frac, h + u + frac * (p + q)), cut["precision"])
    close(cut["recall"], boot[0])
    assert len(boot) == 2001 and np.isfinite(boot[1:]).sum() == r["bootstrap"]["usable"]
    assert np.all((boot[np.isfinite(boot)] >= 0) & (boot[np.isfinite(boot)] <= 1))
    compatible = r.get("rounded_probability_score")
    row = dict(
        key=key,
        source=r["source"],
        target=r["target"],
        seed=int(seed),
        arm=arm,
        view=r["view"],
        state=r["state"],
        cal=t,
        n=n,
        positive=y,
        negative=b,
        r1=cut["recall"],
        p1=cut["precision"],
        r1_whole=cut["feasible_recall"],
        fpr_whole=cut["achieved_fpr"],
        ap=r["score"]["ap"],
        r005=r["score"]["budgets"]["0.005"]["recall"],
        r02=r["score"]["budgets"]["0.02"]["recall"],
        precision=op["precision"],
        recall=op["recall"],
        fpr=op["fpr"],
        dice=op["dice_macro"],
        dice_micro=op["dice_micro"],
        cldice=r["structure"]["cldice"],
        bf1=r["structure"]["bf1"],
        dice_whole=r["whole_structure"].get("dice"),
        cldice_whole=r["whole_structure"].get("cldice"),
        bf1_whole=r["whole_structure"].get("bf1"),
        r1_probability=compatible["budgets"]["0.01"]["recall"] if compatible else None,
        ap_probability=compatible["ap"] if compatible else None,
        review5=r["review"]["5"]["reach"],
        review6=r["review"]["6"]["reach"],
        cover5=r["review"]["5"]["reference_capture"],
        cover6=r["review"]["6"]["reference_capture"],
        sec=r.get("fit", {}).get("sec"),
        peak=r.get("fit", {}).get("peak_gib"),
    )
    for f in (5, 6):
        chain = r["structure"].get("regions", {}).get("fixed_queue", [])
        record = next((p for p in chain if p["allowance"] == f), None)
        row[f"reg{f}"] = None if record is None else record["recall"]
    return row


def audit(folder, out, arms, order=ORDER):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(folder)
    rows = []
    draws = []
    facts = {}
    for pair in order:
        for seed in range(3):
            bank = None
            for arm in arms:
                key = f"{pair}_{seed}_{arm}"
                file = root / "scored" / (key + ".json")
                r = load(file)
                f = file.with_suffix(".boot.npy")
                assert hashfile(f) == r["bootstrap"]["sha256"]
                bt = np.load(f, allow_pickle=False)
                row = verify(r, key, bt)
                if arm in P:
                    if bank is None:
                        bank = r["production"]
                    assert bank == r["production"]
                sig = (row["n"], row["positive"], row["negative"])
                assert sig == facts.setdefault(pair[1], sig)
                rows.append(row)
                draws.append(bt)
    savecsv(out / "runs.csv", rows)
    shape = (len(order), 3, len(arms))
    bt = np.asarray(draws).reshape(shape + (2001,))
    bfile = out / "draws.npy"
    if bfile.exists():
        np.testing.assert_array_equal(np.load(bfile, allow_pickle=False), bt)
    else:
        with bfile.open("xb") as f:
            np.save(f, bt, allow_pickle=False)
    desc = dict(
        facts=facts,
        arms=arms,
        directions=order,
        n=len(rows),
        runs=hashfile(out / "runs.csv"),
        draws=hashfile(bfile),
    )
    save(out / "design.json", desc)
    return report(out)


def report(out):
    out = Path(out)
    info = load(out / "design.json")
    assert info["runs"] == hashfile(out / "runs.csv") and info["draws"] == hashfile(
        out / "draws.npy"
    )
    arms = info["arms"]
    order = info["directions"]
    with (out / "runs.csv").open() as f:
        r = list(csv.DictReader(f))
    shape = (len(order), 3, len(arms))
    assert [v["key"] for v in r] == [f"{p}_{k}_{a}" for p in order for k in range(3) for a in arms]
    val = np.load(out / "draws.npy", allow_pickle=False)
    cols = list(r[0])[11:]
    assert cols[0] == "r1"
    x = {k: np.asarray([float(v[k]) if v[k] else np.nan for v in r]).reshape(shape) for k in cols}
    assert np.allclose(x["r1"], val[:, :, :, 0], atol=1e-10)

    def describe(a):
        data = dict()
        for k, arr in x.items():
            t = arr[:, :, a]
            if np.isfinite(t).all():
                data[k] = dict(
                    mean=float(t.mean()),
                    seed=t.mean(0).tolist(),
                    by_direction=t.mean(1).tolist(),
                    source={
                        s: float(t[[f[0] == s for f in order]].mean())
                        for s in sorted(set(d[0] for d in order))
                    },
                    target={
                        s: float(t[[f[1] == s for f in order]].mean())
                        for s in sorted(set(d[1] for d in order))
                    },
                )
        return data

    def summary(y):
        v = y[..., 0]
        z = y.mean((0, 1))
        ok = np.isfinite(z[1:])
        s = v.mean(1)
        return dict(
            delta=float(z[0]),
            lohi=np.quantile(z[1:][ok], [0.025, 0.975]).tolist(),
            valid=int(ok.sum()),
            seeds=v.mean(0).tolist(),
            win=int((s > 0).sum()),
            loss=int((s < 0).sum()),
            tie=int((s == 0).sum()),
            directions=s.tolist(),
            by_target={
                j: float(s[[p[1] == j for p in order]].mean())
                for j in sorted(set(p[1] for p in order))
            },
            by_source={
                j: float(s[[p[0] == j for p in order]].mean())
                for j in sorted(set(p[0] for p in order))
            },
            without_source={
                j: float(s[[p[0] != j for p in order]].mean())
                for j in sorted(set(p[0] for p in order))
                if any(p[0] != j for p in order)
            },
            without_target={
                j: float(s[[p[1] != j for p in order]].mean())
                for j in sorted(set(p[1] for p in order))
                if any(p[1] != j for p in order)
            },
        )

    tables = {arm: describe(j) for j, arm in enumerate(arms)}
    comparisons = {arm: summary(val[:, :, 0] - val[:, :, j]) for j, arm in enumerate(arms) if j > 0}
    result = dict(by_arm=tables, contrast=comparisons, direction_order=order)
    save(out / "summary.json", result)
    for k in arms:
        r = tables[k]
        print(
            k,
            *[
                round(r[v]["mean"] * 100, 3) if v in r else None
                for v in ("r1", "ap", "dice", "cldice", "bf1")
            ],
            flush=True,
        )
    return result


if __name__ == "__main__":
    labels = sys.argv[3].split(",") if len(sys.argv) > 3 else A
    order = sys.argv[4].split(",") if len(sys.argv) > 4 else ORDER
    audit(*sys.argv[1:3], labels, order)
