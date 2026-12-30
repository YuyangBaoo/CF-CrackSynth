"""Verify prespecified ancillary networks before obtaining prospective scores."""

from pathlib import Path
import sys, json
import anchors, scenes, contexts as q
import freeze_fits as core

MECHANISM = ["union_self", "direct_kl", "union_local", "clean_bce", "clean_direct"]
SECONDARY = core.main + ["source", "H", "direct_screened", "replay"]


def extra(folder, records):
    d = Path(folder)
    inp = core.get(d / "input.json")
    assert inp == core.get("common/input.json")
    data = {}
    records = records["common"]
    assert len(list((d / "fit").glob("*.json"))) == 75
    for j, s in enumerate(q.D):
        for seed in (0, 1, 2):
            b = f"{j}_{seed}_"
            v = core.get(Path("common/fit") / (b + "union.json"))
            assert v["state"] == records[b + "union"]["tensor"]
            for arm in MECHANISM:
                key = b + arm
                f = d / "fit" / (key + ".json")
                x = core.get(f)
                for k in [
                    "carrier_digest",
                    "source_digest",
                    "seed",
                    "source",
                    "view",
                    "target",
                    "base",
                    "anchor",
                    "production",
                ]:
                    assert x[k] == v[k], (key, k)
                assert x["arm"] == arm and x["fit"]["steps"] == 100 and x["fit"]["lr"] == 0.00005
                cal = x["source_val"]
                assert cal["uid_digest"] == v["source_val"]["uid_digest"]
                assert cal["threshold"] == min(
                    float(k) for k, y in cal["curve"].items() if y == max(cal["curve"].values())
                )
                state = core.gen.load_state(x, d / "weights")
                assert anchors.state_hash(state) == x["state"]
                data[key] = dict(
                    tensor=x["state"],
                    record=q.sha(f),
                    source=s,
                    arm=arm,
                    seed=seed,
                    cut=cal["threshold"],
                    view=x["view"],
                    calibration=cal["uid_digest"],
                )
    return dict(models=data, ids=inp["ids"], rgb=inp["rgb"])


def verify(out, info, parts):
    lock = core.get("lock.json")
    assert q.sha("models.json") == lock["models_sha256"]
    a = extra("mechanism", core.get("models.json"))
    frames = core.get(info)
    assert frames["lock"] == q.sha("lock.json")
    adapt = {}
    for d in parts:
        assert d in ("bridge", "lsu")
        folder = Path("adapt_" + d)
        meta = core.get(folder / "input.json")
        assert len(set(meta["uid"])) == 64 and meta["ids"] == scenes.ids_digest(meta["uid"])
        assert meta["lock"] == q.sha("qualify2.json")
        assert meta["tag"] == d + "_train"
        assert (meta["ids"], meta["rgb"]) == (
            frames["support"][d]["ids"],
            frames["support"][d]["rgb"],
        )
        states = core.verify(folder, folder / "weights", SECONDARY, meta["ids"], target=meta["tag"])
        for name, v in states.items():
            if v["arm"] == "source":
                assert v["tensor"] == core.get("models.json")["common"][name]["tensor"]
        adapt[d] = dict(models=states, rgb=meta["rgb"], ids=meta["ids"])
    obj = dict(
        mechanism=a,
        adapt=adapt,
        test=frames["test"],
        data=q.sha(info),
        lock=q.sha("lock.json"),
        models=q.sha("models.json"),
    )
    q.writeonce(Path(out), obj)
    print(out, q.sha(out))


if __name__ == "__main__":
    verify(sys.argv[1], sys.argv[2], sys.argv[3:])
