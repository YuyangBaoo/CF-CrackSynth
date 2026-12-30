"""Additional audit of the previously fixed teacher on independent annotations.
Read-only. No adaptation. Count native reference pixels inside the exact training eligibility mask.
The carriers in the primary training experiment are TUT only. These targets are diagnostic inputs.
"""

from pathlib import Path
import json, sys, csv
import numpy as np
from field_stats import totals, arrayhash
from field_engine import inputs
from paired_history import D, save, load, savecsv, hashfile


def score(samples):
    a = np.asarray(samples, dtype=np.float64)
    assert a.ndim == 2 and a.shape[1] == 5 and np.all(a >= 0)
    tp, n, cells, eligible, error = a.T
    assert np.all(
        (cells >= 0)
        & (tp <= cells)
        & (eligible <= cells)
        & (error <= tp)
        & (error <= eligible)
        & (n >= 1)
    )
    assert np.all((tp - error) <= cells - eligible)
    has = tp > 0
    assert has.any() and eligible.sum() > 0
    return dict(
        reviewed=int(n.sum()),
        pairs=len(a),
        no_valid_pixels=int((cells == 0).sum()),
        positives=int(tp.sum()),
        eligible=int(eligible.sum()),
        native=int(cells.sum()),
        missed=int(error.sum()),
        miss=error.sum() / tp.sum(),
        contaminated=error.sum() / eligible.sum(),
        share=eligible.sum() / cells.sum(),
        reference=tp.sum() / cells.sum(),
        relative_risk=(error.sum() / eligible.sum()) / (tp.sum() / cells.sum()),
        n_positive=int(has.sum()),
        any_conflict=int((error > 0).sum()),
        whole_conflict=int(((error == tp) & has).sum()),
        photo_mean=np.mean(error[has] / tp[has]),
    )


def record(s, group, target, root="panels", scoring="scoring.json"):
    from contexts import start
    import scenes, material as m, anchors, torch

    anchors.setup(0)
    release = load(scoring)
    init = load("models.json")
    assert hashfile("models.json") == release["models"]
    d = release["test"][group]
    photo, rgb = inputs(root, group, d)
    height = np.load(photo / "hw.npy", allow_pickle=False)
    truth = np.load(photo / "pos.npy", allow_pickle=False, mmap_mode="r")
    omit = (
        np.load(photo / "void.npy", allow_pickle=False, mmap_mode="r")
        if group == "bridge"
        else None
    )
    path = Path(target) / group / (str(s) + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    anchor = init["common"][str(s) + "_0_source"]["tensor"]
    weights = start(D[s], 0)
    assert anchors.state_hash(weights) == anchor
    if path.exists():
        old = load(path)
        assert old["anchor"] == anchor and old["manifest"] == d["manifest"]
        return
    net = m.model()
    net.load_state_dict(weights)
    net.cuda().eval()
    rows = []
    log = []
    for j in range(0, len(rgb), 96):
        part = slice(j, j + 96)
        # Prediction and mask construction use color values and teacher outputs only.
        with torch.no_grad():
            preds = m.predict(net, rgb[part], flip=True, batch=8)
            safe = np.stack([scenes.safe(p) for p in preds])
        assert safe.dtype == np.bool_
        log.append(
            dict(
                index=j,
                rgb=arrayhash(rgb[part]),
                prediction=arrayhash(preds),
                allowed=arrayhash(safe),
            )
        )
        area = totals(height[part], None if omit is None else omit[part])
        truthpart = truth[part]
        assert np.all(truthpart <= area)
        for x, y, z in zip(safe, truthpart, area, strict=True):
            rows.append([int(y.sum()), 1, int(z.sum()), int(z[x].sum()), int(y[x].sum())])
    assert len(rows) == len(rgb)
    result = score(rows)
    save(
        path,
        dict(
            group=group,
            teacher=D[s],
            anchor=anchor,
            manifest=d["manifest"],
            rows=rows,
            columns=["reference", "unit", "valid_area", "eligible", "wrong"],
            program=hashfile(__file__),
            chunks=log,
            summary=result,
        ),
    )
    print(
        group,
        s,
        result["missed"],
        result["positives"],
        round(100 * result["miss"], 3),
        round(100 * result["contaminated"], 3),
        flush=True,
    )


def summarize(folder):
    scopes = []
    allrows = []
    root = Path(folder)
    cache = load("access.json")
    release = load("scoring.json")
    models = load("models.json")
    out = {}
    for g, seed in zip(["bridge", "uk", "lsu", "nccd"], range(918753, 918757)):
        if not (root / g).is_dir():
            continue
        d = cache["counts"][g]
        temp = []
        for s, name in enumerate(D):
            path = root / g / (str(s) + ".json")
            r = load(path)
            assert r["program"] == hashfile(__file__)
            assert (
                r["group"] == g
                and r["teacher"] == name
                and r["anchor"] == models["common"][f"{s}_0_source"]["tensor"]
            )
            assert r["manifest"] == release["test"][g]["manifest"]
            z = score(r["rows"])
            assert z == r["summary"] and z["positives"] == d["native_pos"] and z["pairs"] == d["n"]
            assert z["native"] == d["native_area"] - d.get("ignored", 0)
            temp.append(np.array(r["rows"], dtype=np.int64))
            allrows.append(dict(collection=g, source=name, **z))
        assert all(np.array_equal(t[:, :3], temp[0][:, :3]) for t in temp)
        x = np.stack(temp)
        combined = score(x.reshape(-1, 5))
        allrows.append(dict(collection=g, source="all", **combined))
        p = x[0, :, 0] > 0
        obs = (x[:, :, 4] > 0).sum(0)
        desc = dict(
            any_teacher=int((obs > 0).sum()),
            all_teachers=int((obs == 5).sum()),
            photos=int(p.sum()),
            unique=d["n"],
        )
        if g in ("bridge", "uk"):
            v = x.sum(0).astype(float)
            rng = np.random.default_rng(seed)
            # Resample the same images across all teachers. No pixel independence assumption.
            z = np.stack([v[:, 0], v[:, 3], v[:, 4]], axis=1)
            values = []
            for j in range(40):
                w = rng.multinomial(len(z), np.full(len(z), 1 / len(z)), size=250)
                pp, k, h = (w @ z).T
                assert np.all(pp > 0) and np.all(k > 0)
                values.append(np.stack((h / pp, h / k), axis=1))
            lo, hi = np.quantile(np.vstack(values), [0.025, 0.975], axis=0, method="linear")
            desc.update(
                draws=10000,
                seed=seed,
                miss_interval=[lo[0], hi[0]],
                contamination_interval=[lo[1], hi[1]],
            )
        out[g] = desc
        print(g, round(100 * combined["miss"], 3), round(100 * combined["contaminated"], 3), desc)
    savecsv(root / "totals.csv", allrows)
    save(root / "uncertainty.json", out)


if __name__ == "__main__":
    if sys.argv[1] == "read":
        summarize(sys.argv[2])
    elif sys.argv[1] == "measure":
        for g in sys.argv[3].split(","):
            for s in sys.argv[4]:
                record(int(s), g, sys.argv[2])
    else:
        raise ValueError(sys.argv[1])
