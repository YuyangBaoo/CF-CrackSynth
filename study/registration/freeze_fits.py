"""Verify model tensors, image identity, the matched intervention banks and validation selector.
The frozen records define every network and cut included in the principal comparisons.
"""

import sys, json, itertools, collections, hashlib
from pathlib import Path
import anchors, generalize as gen, material as m, contexts as q, scenes
import torch

main = ["union", "direct", "union_shuffle"]
controls = ["source", "direct_screened", "H", "v6_unlinked", "v6", "st", "replay"]
decoder = main + ["replay"]


def get(path):
    return json.loads(Path(path).read_bytes())


def verify(label, weights, modes, carrier, source="real", target="tutproxy"):
    folder = Path(label) / "fit"
    total = 3 * len(m.D) * len(modes)
    assert len(list(folder.glob("*.json"))) == total
    data = {}
    for i, s in enumerate(m.D):
        for seed in range(3):
            log = {}
            for arm in modes:
                name = f"{i}_{seed}_{arm}"
                fit = folder / (name + ".json")
                r = get(fit)
                log[arm] = r
                assert (
                    r["source"],
                    r["seed"],
                    r["arm"],
                    r["base"],
                    r["target"],
                    r["carrier_digest"],
                ) == (s, seed, arm, source, target, carrier)
                if source == "real":
                    assert r["view"] == "hybrid"
                    if arm == "source":
                        assert r["state"] == r["anchor"]
                    assert all(r[k] == log["union"][k] for k in ("anchor", "source_digest"))
                else:
                    assert (
                        r["view"] == "rgb"
                        and r["checkpoint"] == get(Path(label) / "plan.json")["checkpoint"]
                    )
                val = r["source_val"]
                assert [round(float(x) * 100) for x in sorted(val["curve"], key=float)] == list(
                    range(10, 91, 5)
                )
                cut = min(
                    float(k) for k, v in val["curve"].items() if v == max(val["curve"].values())
                )
                assert abs(cut - val["threshold"]) < 1e-9 and val["n"] > 0
                state = gen.load_state(r, weights)
                assert anchors.state_hash(state) == r["state"]
                del state
                data[name] = dict(
                    tensor=r["state"],
                    record=q.sha(fit),
                    source=s,
                    arm=arm,
                    seed=seed,
                    cut=val["threshold"],
                    view=r["view"],
                    calibration=val["uid_digest"],
                )
            assert all(log[a]["production"] == log["union"]["production"] for a in main)
            if target == "tutproxy" and seed == 0:
                field = "reproduced" if source == "real" else "pilot_verified"
                assert all(log[a][field] for a in main)
            if source != "real":
                orig = get(Path("common/fit") / f"{i}_{seed}_union.json")["production"]
                assert (
                    orig["full_rgb"] == log["union"]["production"]["inputs"]
                    and orig["targets"] == log["union"]["production"]["targets"]
                )
    print(label, total, "verified")
    return data


def run(out, *more):
    if not more:
        common = get("common/input.json")
        strong = get("strong/plan.json")
        assert len(set(common["uid"])) == 64
        assert common["ids"] == strong["inputs"] == scenes.ids_digest(common["uid"])
        assert common["rgb"] == strong["rgb"]
        assert strong["selection"] == common["lock"] == q.sha("qualify2.json")
        assert strong["reference_cut"] == 0.9
        assert strong["checkpoint"] == q.sha(q.ROOT / "U-MiT_best_val.pth")
        a = verify("common", "frozen", main + controls, common["ids"])
        b = verify("strong", "strong/weights", decoder, common["ids"], "published_tail")
        data = dict(
            common=a,
            strong=b,
            original=dict(
                checkpoint=strong["checkpoint"],
                cut=strong["reference_cut"],
                tail=strong["init_tail"],
            ),
            carriers=dict(count=64, ids=common["ids"], rgb=common["rgb"]),
            selection=strong["selection"],
        )
    else:
        data = {}
        for path in more:
            common = get(Path(path) / "input.json")
            assert len(set(common["uid"])) == 64 and common["ids"] == scenes.ids_digest(
                common["uid"]
            )
            assert common["lock"] == q.sha("qualify2.json")
            a = verify(
                path,
                Path(path) / "weights",
                main + ["source", "H", "direct_screened", "replay"],
                common["ids"],
                target=common["tag"],
            )
            data[common["tag"]] = dict(models=a, ids=common["ids"], rgb=common["rgb"])
    q.writeonce(Path(out), data)
    print(out, q.sha(out))


if __name__ == "__main__":
    run(*sys.argv[1:])
