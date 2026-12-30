"""Preserve the same images, records, and six patch/head checks on a larger published model.
The underlying checkpoint is not redistributed. Store the trained 7121-parameter tail and BN buffers.
"""

import time, sys, json
from pathlib import Path
import torch
import numpy as np
from scipy.special import expit
import decoder_check as dc, anchors, material as m, fastscore as fs, scenes, contexts as q
import paired_changes as c, reference_umit as pub
import generalize as gen
from pilot import cache


def prepare():
    anchors.setup(0)
    model = pub.read_model(q.ROOT / "U-MiT_best_val.pth").eval()
    for p in model.parameters():
        p.requires_grad_(False)
    head = dc.Head(model).eval()
    for p in head.parameters():
        p.requires_grad_(True)
    assert (
        sum(v.numel() for v in model.parameters()) == 64123409
        and sum(v.numel() for v in model.parameters() if v.requires_grad) == 7121
    )
    start = anchors.cp(head)
    return model, head, start


def run(out, lock):
    assert q.selected(lock) == "hybrid"
    path = Path(out)
    path.mkdir(exist_ok=True)
    net, head, initial = prepare()
    w = path / "weights"
    record = path / "fit"
    old = json.loads((q.ROOT / "reference2/calibration.json").read_bytes())
    assert (
        old["normalization"] == "unit" and old["n_val"] == 5000 and old["weights"] == pub.EXPECTED
    )
    ids, xx = q.support("tutproxy")
    cfg = dict(
        inputs=scenes.ids_digest(ids),
        rgb=c.digest(xx),
        checkpoint=pub.EXPECTED,
        operation="last block and head only",
        weight_decay=0.01,
        lr=0.00005,
        preprocessing="[0,1] RGB",
        init_tail=anchors.state_hash(initial),
        selection=q.sha(lock),
        reference_cut=old["threshold"],
        total=64123409,
        updated=7121,
    )
    if not (path / "plan.json").exists():
        q.writeonce(path / "plan.json", cfg)
    assert json.loads((path / "plan.json").read_bytes()) == cfg
    for i, s in enumerate(q.D):
        src, xy = cache(s, "train", True)
        val, (x, y) = cache(s, "val", True)
        head.load_state_dict(initial)
        features = dc.features(net, x, head)
        basis = c.basis(xy[1])
        for seed in range(3):
            arms = ["union", "direct", "union_shuffle", "replay"]
            if all((record / f"{i}_{seed}_{arm}.json").exists() for arm in arms):
                continue
            b = time.monotonic()
            head.load_state_dict(initial)
            raw, lab = c.shocks(xx, basis, seed)
            key = c.digest(raw)
            geo = c.digest(lab)
            pack = dc.training_features(net, head, xy, raw, lab, seed)
            elapsed = time.monotonic() - b
            print("cache", i, seed, round(elapsed, 2), flush=True)
            for arm in arms:
                file = record / f"{i}_{seed}_{arm}.json"
                if file.exists():
                    continue
                state, info = dc.fit(head, initial, *pack, seed, arm, 0.00005)
                tag = anchors.state_hash(state)
                assert tag == info["sha256"]
                if seed == 0:
                    dev = json.loads((Path("headdev") / f"{i}_0_5e-05_{arm}.json").read_bytes())
                    assert (
                        tag == dev["fit"]["sha256"]
                        and key == dev["render"]
                        and geo == dev["targets"]
                    ), ("pilot identity", i, arm)
                p = dc.predict(head, features)
                cal = fs.calibrate(y, expit(p))
                cal["uid_digest"] = scenes.ids_digest(val)
                gen.store_state(state, w / (tag + ".pt"))
                row = dict(
                    source=s,
                    source_digest=scenes.ids_digest(src),
                    seed=seed,
                    arm=arm,
                    base="published_tail",
                    view="rgb",
                    carrier_digest=cfg["inputs"],
                    target="tutproxy",
                    state=tag,
                    checkpoint=pub.EXPECTED,
                    production=dict(inputs=key, targets=geo),
                    fit=info,
                    cache_sec=elapsed,
                    source_val=cal,
                    pilot_verified=seed == 0,
                )
                q.writeonce(file, row)
                print(file.stem, tag[:12], round(info["sec"], 2), flush=True)
            del pack, raw, lab
        del features, basis, xy
    assert len(list(record.glob("*.json"))) == 60
    print("complete", flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
