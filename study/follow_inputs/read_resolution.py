"""Reconcile all fields of the 256 and 512 grid checks with the main concrete decisions.
Subpanel thresholds use that subpanel's own negative area. No resampling, model selection or tests here.
"""

from pathlib import Path
import csv, sys, numpy as np
from one_identity import load, digest, save
from one_result import savecsv


def run(root, inferences, home, out, design, roster):
    index = load(Path(home) / "roster.json")
    assert digest(Path(home) / "roster.json") == roster and index["planned"] == design
    assert digest("one_lock.json") == design
    plan = load("one_lock.json")
    block = Path(home) / "concrete"
    assert digest(block / "encoding.json") == index["test"]["concrete"]["encoding"]
    reference = load(block / "encoding.json")["rows"]
    uid = [i for i, _, _, _ in reference]
    first = sum(int(i.split("_")[-1]) <= 303 for i in uid)
    samples = {"all": reference, "first": reference[:first], "last": reference[first:]}
    path = Path(out)
    path.mkdir(exist_ok=False)
    detail = []
    stats = []
    contrasts = []
    identity = {"roster": roster, "plan": design, "files": {}}
    for side in [256, 512]:
        profiles = {}
        for mode in plan["rules"]["arms"]:
            scope, arm = mode.split("/")
            profiles[arm] = {}
            for k in range(15):
                file = f"{k // 3}_{k % 3}_{arm}.json"
                src = Path(root) / str(side) / file
                row = load(src)
                identity["files"][str(side) + "/" + file] = digest(src)
                ref = load(Path(inferences) / scope / "concrete" / file)
                assert (
                    row["tensor"] == ref["model"]["tensor"]
                    and row["sample"] == ref["model"]["locked"] == roster
                )
                assert row["arm"] == ref["model"]["arm"] == arm and row["side"] == side
                if side == 256:
                    assert row["logits"] == ref["model"]["logits"]
                    for t in ("ap", "cuts", "P", "N"):
                        assert row["tests"]["all"][t] == ref[t]
                for name, sub in samples.items():
                    result = row["tests"][name]
                    assert (
                        result["n"] == len(sub)
                        and result["P"] == sum(i[1] for i in sub)
                        and result["N"] + result["P"] == sum(i[2] for i in sub)
                    )
                    cut = result["cuts"]["0.01"]
                    assert (
                        abs((cut["tp"] + cut["alpha"] * cut["tied_p"]) / result["P"] - cut["r"])
                        < 1e-10
                    )
                    detail.append(
                        dict(
                            size=side,
                            subset=name,
                            arm=arm,
                            k=k,
                            source=row["source"],
                            seed=row["seed"],
                            n=len(sub),
                            pos=result["P"],
                            neg=result["N"],
                            r1=cut["r"],
                            precision=cut["prec"],
                            ap16=result["ap"]["ap16"],
                            low=result["ap"]["lower"],
                            high=result["ap"]["upper"],
                        )
                    )
                    profiles[arm].setdefault(name, []).append(cut["r"])
            for name, sub in samples.items():
                values = [
                    x
                    for x in detail
                    if x["size"] == side and x["subset"] == name and x["arm"] == arm
                ]
                assert [v["k"] for v in values] == list(range(15))
                stats.append(
                    dict(
                        size=side,
                        subset=name,
                        arm=arm,
                        n=len(sub),
                        positive=values[0]["pos"],
                        **{
                            f: float(np.mean([r[f] for r in values]))
                            for f in ("r1", "precision", "ap16", "low", "high")
                        },
                    )
                )
        for name in samples:
            for arm in ("one_direct", "union"):
                diff = np.subtract(profiles["one_conf"][name], profiles[arm][name]).reshape(5, 3)
                changes = diff.mean(1)
                contrasts.append(
                    dict(
                        size=side,
                        subset=name,
                        method="one_conf",
                        control=arm,
                        r1=float(diff.mean()),
                        positive_fits=int((diff > 0).sum()),
                        positive_sources=int((changes > 0).sum()),
                        minimum=float(changes.min()),
                        maximum=float(changes.max()),
                    )
                )
            print(
                side,
                name,
                len(samples[name]),
                [round(100 * r["r1"], 4) for r in stats[-3:]],
                [round(100 * r["r1"], 4) for r in contrasts[-2:]],
            )
    assert (
        len(detail) == 270
        and len(stats) == 18
        and len(contrasts) == 12
        and len(identity["files"]) == 90
    )
    savecsv(path / "runs.csv", detail)
    savecsv(path / "means.csv", stats)
    savecsv(path / "differences.csv", contrasts)
    save(path / "identity.json", identity)


if __name__ == "__main__":
    run(*sys.argv[1:])
