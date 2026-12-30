"""Sensitivity to one bridge photograph having no individually evaluable area.
Use the saved grid scores. A location is chosen solely from the unmasked model output.
"""

from pathlib import Path
import numpy as np, json, sys
from paired_history import load, save, savecsv, hashfile


def run(root, earlier, folder, out):
    out = Path(out)
    out.mkdir(exist_ok=False)
    manifest = load("scoring.json")["test"]["bridge"]
    base = Path(folder) / "bridge"
    assert hashfile(base / "manifest.json") == manifest["manifest"]
    assert hashfile(base / "void.npy") == manifest["reference"]["void.npy"]
    h = load(base / "manifest.json")
    void = np.load(base / "void.npy", allow_pickle=False)
    sizes = np.load(base / "hw.npy", allow_pickle=False)
    nominal = sizes.astype(np.int64).prod(1)
    keep = void.sum((1, 2)) < nominal
    assert keep.sum() == 974
    [j] = np.flatnonzero(~keep)
    print(j, h["ids"][j], nominal[j])
    from field_stats import totals

    full = totals(sizes, void)
    k = full.reshape(len(full), 16, 16, 16, 16).sum((2, 4)).reshape(len(full), 256)
    rows = []
    means = []
    for scope, tag in [
        ("common", "direct"),
        ("common", "union"),
        ("common", "union_shuffle"),
        ("mechanism", "union_self"),
        ("single", "one_direct"),
        ("single", "one_conf"),
    ]:
        group = []
        for a in range(5):
            for b in range(3):
                key = f"{a}_{b}_{tag}"
                path = (
                    Path(earlier if scope == "single" else root) / scope / "bridge" / (key + ".npz")
                )
                rec = load(path.with_suffix(".json"))
                assert (
                    rec["identity"] == manifest["manifest"] and hashfile(path) == rec["rows_sha256"]
                )
                with np.load(path, allow_pickle=False) as data:
                    assert np.array_equal(data["pos"] + data["neg"], full.sum((1, 2)))
                    blank = data["pos"] == 0
                    alarm = data["src_fp"] > 0
                    assert not alarm[j] and blank[j] and (blank & keep).sum() == 720
                    nominated = np.argsort(-data["grid_score"], kind="stable")
                    want = nominated[:97]
                    revised = nominated[keep[nominated]][:97]
                    hit = data["grid_pos"] > 0
                    valid = k[np.arange(len(full)), data["grid_id"]] > 0
                    assert not valid[j] and not hit[j]
                    yes = nominal[j]
                    row = dict(
                        scope=scope,
                        arm=tag,
                        key=key,
                        n=975,
                        ignored=1,
                        fully_ignored_area=int(yes),
                        alarms=int((blank & alarm).sum()),
                        total_blank=int(blank.sum()),
                        evaluable_blank=int((blank & keep).sum()),
                        chosen=int(j in want),
                        location_void=int((~valid[want]).sum()),
                        hits=int(hit[want].sum()),
                        revised_hits=int(hit[revised].sum()),
                        size=len(want),
                    )
                    assert row["hits"] == rec["queue"]["0.1"]["hits"]
                    assert row["alarms"] == rec["operating"]["blank_alarms"]
                    group.append(row)
                    rows.append(row)
        means.append(
            dict(
                scope=scope,
                method=tag,
                **{f: float(np.mean([w[f] for w in group])) for f in list(group[0])[3:]},
            )
        )
        print(
            tag,
            *(
                round(means[-1][f], 3)
                for f in ["alarms", "chosen", "location_void", "hits", "revised_hits"]
            ),
        )
    savecsv(out / "runs.csv", rows)
    savecsv(out / "mean.csv", means)
    save(
        out / "record.json",
        dict(
            index=int(j), id=h["ids"][j], reference=manifest["manifest"], script=hashfile(__file__)
        ),
    )


if __name__ == "__main__":
    run(*sys.argv[1:])
