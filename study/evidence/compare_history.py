"""Paired comparisons across frozen historical families. Requires the audited grouped summaries.
The output is conditional on the selected starts, images and validation choices.
"""

from pathlib import Path
import csv, hashlib, json, sys, itertools
import numpy as np
from paired_history import ORDER, D, load, save, savecsv, hashfile

METRICS = "r1 p1 r005 r02 ap precision recall fpr dice cldice bf1 cover5 cover6".split()
FAMILY = (
    "past_common",
    "past_mechanism",
    "past_strong",
    "history",
    "history_b",
    "history_c",
    "past_single",
    "past_labels",
    "history_mix",
    "past_mixcommon",
)


def read_one(root, folder):
    base = root / folder
    d = load(base / "design.json")
    assert d["directions"] == ORDER
    assert d["runs"] == hashfile(base / "runs.csv")
    assert d["draws"] == hashfile(base / "draws.npy")
    allraw = np.load(base / "draws.npy", allow_pickle=False)
    assert allraw.shape == (20, 3, len(d["arms"]), 2001)
    with (base / "runs.csv").open(encoding="utf8", newline="") as f:
        r = list(csv.DictReader(f))
    assert [m["key"] for m in r] == [
        f"{p}_{j}_{a}" for p in ORDER for j in range(3) for a in d["arms"]
    ]
    arms = {}
    for ix, k in enumerate(d["arms"]):
        records = r[ix :: len(d["arms"])]
        out = {}
        for measure in METRICS:
            v = np.array([float(x[measure]) if x[measure] else np.nan for x in records]).reshape(
                20, 3
            )
            if np.isfinite(v).all():
                out[measure] = v
        v = allraw[:, :, ix]
        np.testing.assert_allclose(v[:, :, 0], out["r1"], rtol=1e-12)
        for s in range(5):
            index = np.array([j for j, direction in enumerate(ORDER) if int(direction[0]) == s])
            for j in range(3):
                if folder.startswith("past_"):
                    assert len({records[i * 3 + j]["state"] for i in index}) == 1
        arms[folder + "/" + k] = dict(draws=v, records=records, values=out)
    return d, arms


def plan(arms):
    # Only comparisons with explicit questions. Descriptive, not a new model-selection step.
    comp = {}

    def add(question, k, v):
        if k not in arms or v not in arms or k == v:
            return
        comp.setdefault((k, v), question)

    for f in FAMILY:
        for key in sorted(arms):
            if not key.startswith(f + "/"):
                continue
            if f in ("past_labels", "past_single"):
                continue
            base = {
                "past_mechanism": "past_common",
                "history_b": "history",
                "history_c": "history",
            }.get(f, f)
            add("Paired and controls", base + "/union", key)
    for a, b in [
        ("history", "past_common"),
        ("history_b", "past_mechanism"),
        ("history_mix", "past_mixcommon"),
    ]:
        for t in arms:
            if t.startswith(a + "/"):
                add("Destination carriers minus common", t, b + "/" + t.split("/")[1])
    for a, b in [("history_mix", "history"), ("past_mixcommon", "past_common")]:
        for t in arms:
            if t.startswith(a + "/"):
                add("CSF mixed start minus real start", t, b + "/" + t.split("/")[1])
    for a in ["v6", "H", "source", "st"]:
        add("Transform effect", "history/" + a, "history_c/" + a + "_raw")
    for a in ["H", "source", "st"]:
        add("Prior in color", "history_c/v6_raw", "history_c/" + a + "_raw")
        add("Prior on common", "past_common/v6", "past_common/" + a)
        add("Prior on destination", "history/v6", "history/" + a)
    for f in ["history", "past_common", "history_mix", "past_mixcommon"]:
        for a in ["source", "H", "direct", "replay"]:
            add("Teacher screening", f + "/direct_screened", f + "/" + a)
    for a in [
        "direct_fixed",
        "union",
        "union_shuffle",
        "union_masked",
        "union_shuffle_masked",
        "direct_masked",
        "union_pos",
    ]:
        add(
            "Fixed or ignored annulus",
            "history_c/union_fixed",
            ("history/" if a in ("union", "union_shuffle") else "history_c/") + a,
        )
    for a, b in [
        ("union_masked", "direct_masked"),
        ("union_masked", "union_shuffle_masked"),
        ("union_fixed", "direct_fixed"),
    ]:
        add("Band control", "history_c/" + a, "history_c/" + b)
    add("Coupling matched", "history_b/union_coupled", "history_b/union_coupled_shuffle")
    for name in arms:
        if name.startswith(
            ("past_single/", "past_common/", "past_mechanism/", "past_strong/", "past_mixcommon/")
        ):
            add("Single-view diagnosis", "past_single/one_conf", name)
        if name.startswith(("past_common/", "past_mechanism/")):
            add("Confidence and controls", "past_mechanism/union_self", name)
    for n, base, method in [
        ("one", "past_single/one_direct", "past_single/one_conf"),
        ("two", "past_common/direct", "past_common/union"),
    ]:
        latent = "past_labels/" + n + "_"
        for what in ["native", "random", "shift", "complete"]:
            add("Additional annotation versus Direct", latent + what, base)
            add("Without versus with additional labels", method, latent + what)
            add("Native omissions", latent + "native", latent + what)
            add("Complete labels", latent + "complete", latent + what)
    return comp


def regions():
    yield "all", "all", list(range(20))
    for j, scope in enumerate(["source", "target"]):
        for i, k in enumerate(D):
            yield scope, k, [n for n, pair in enumerate(ORDER) if pair[j] == str(i)]
    for i, k in enumerate(ORDER):
        yield "direction", k, [i]


def summarize(raw, x, ix):
    a = raw[ix]
    v = a.mean((0, 1))
    per = a.mean(axis=0)[:, 0]
    bydir = a.mean(axis=1)[:, 0]
    vals = v[1:][np.isfinite(v[1:])]
    assert len(vals) >= 1800, len(vals)
    lo, hi = np.quantile(vals, [0.025, 0.975], method="linear")
    out = dict(
        ndir=len(ix),
        valid=len(vals),
        r1=v[0],
        lo=lo,
        hi=hi,
        r1_s0=per[0],
        r1_s1=per[1],
        r1_s2=per[2],
        r1_sd=per.std(ddof=1),
        r1_best=bydir.max(),
        r1_worst=bydir.min(),
        r1_above=int((bydir > 0).sum()),
        r1_equal=int((bydir == 0).sum()),
    )
    for k in METRICS[1:]:
        out[k] = None if k not in x else x[k][ix].mean()
    return out


def report(root, dest, subset=FAMILY):
    base = Path(root)
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    arms = {}
    meta = {}
    ref = None
    for f in subset:
        d, a = read_one(base, f)
        if ref is None:
            ref = d["facts"]
        assert d["facts"] == ref
        assert not (set(a) & set(arms))
        arms.update(a)
        meta[f] = hashfile(base / f / "design.json")
    raw = []
    for name, z in arms.items():
        for region, k, ix in regions():
            raw.append(
                dict(method=name, scope=region, unit=k, **summarize(z["draws"], z["values"], ix))
            )
    savecsv(out / "estimates.csv", raw)
    diff = []
    comp = plan(arms)
    for (m, n), q in comp.items():
        a, b = arms[m], arms[n]
        v = {k: x - b["values"][k] for k, x in a["values"].items() if k in b["values"]}
        d = a["draws"] - b["draws"]
        for region, k, ix in regions():
            diff.append(
                dict(question=q, left=m, right=n, scope=region, unit=k, **summarize(d, v, ix))
            )
    savecsv(out / "contrasts.csv", diff)
    save(
        out / "index.json",
        dict(
            origins=meta,
            scales="Fractions. Direction means average three fitted results. Sources and destinations have equal weight. The 95% R1 limits jointly resample filename families within each destination, conditional on these fits. Other metrics are point estimates. No adjustment for selection or multiplicity.",
            directions=ORDER,
            methods=len(arms),
            pairs=len(comp),
            n=sum(len(z["records"]) for z in arms.values()),
            digests={f: hashfile(out / f) for f in ("estimates.csv", "contrasts.csv")},
        ),
    )
    print(len(arms), "methods", len(comp), "contrasts", len(raw), len(diff), "records")


if __name__ == "__main__":
    report(sys.argv[1], sys.argv[2], sys.argv[3].split(",") if len(sys.argv) > 3 else FAMILY)
