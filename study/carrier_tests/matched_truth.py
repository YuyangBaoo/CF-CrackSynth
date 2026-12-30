"""Do the benefits of Paired or Confidence over Direct persist when true
positives on an unlabeled training surface are progressively restored?

Only TUT training photographs and old validation transfers. Counts refer
to positive labels restored on two copies, with Direct's exact query set.
No label from a test collection is used for training or model choice.
"""

from pathlib import Path
import sys, json
import numpy as np
import torch
import tile_budget as train
import additions
from one_identity import digest, load
from tile_budget import q, c, m, it, scenes, anchors, pilot, area_rank, gen

DISCLOSURES = ("edits", "random", "whole", "entropy", "top", "full")
LOSSES = ("union", "union_self")


def run(sources="01234", seeds="0", choices="full,edits", base="trial_tiles", out="trial_matched"):
    additions.install()
    old = Path(base)
    dest = Path(out)
    dest.mkdir(exist_ok=True)
    assert set(choices.split(",")) <= set(DISCLOSURES)
    keys, rgb = q.support("tutproxy")
    with np.load("truth_tut14.npz", allow_pickle=False) as z:
        assert keys == z["ids"].tolist() and z["rgb"].item() == c.digest(rgb)
        gt = z["label"]
        assert gt.dtype == bool and gt.shape == (64, 256, 256) and gt.sum() == 127397
    mode = q.selected("qualify2.json")
    carriers = c.from_uint(rgb, mode, True)
    val = {}
    for t in q.D:
        vk, (a, b) = q.cache(t, "val", True)
        assert set(keys).isdisjoint(vk)
        val[t] = (c.from_uint(a, mode, True), b.astype("u1"), vk)
    for sid in sources:
        s = q.D[int(sid)]
        src, xy = q.cache(s, "train", True)
        assert set(keys).isdisjoint(src)
        cal = q.calibration_set(s, mode)
        edt = c.basis(xy[1])
        for seed in map(int, seeds):
            anchors.setup(seed)
            start = q.start(s, seed)
            ns = sid + "_" + str(seed) + "_"
            model = m.model()
            full, y = c.shocks(rgb, edt, seed)
            x = c.from_uint(full, mode)
            bank = dict(full_rgb=c.digest(full), inputs=c.digest(x), targets=c.digest(y))
            del full
            order = it.epochs(64, len(x), 70211 + seed)
            tiles, _, _ = train.decisions(start, x, carriers, y, order, seed)
            tiles["full"] = np.ones_like(gt)
            for assignment in choices.split(","):
                fixed = old / "fit" / (ns + assignment + ".json")
                ref = load(fixed)
                asked = tiles[assignment]
                assert c.digest(asked) == ref["queried"]["ids"]
                assert ref["queried"]["labelled"] == int(asked.sum())
                assert ref["production"] == bank and ref["anchor"] == anchors.state_hash(start)
                assert ref["carrier_digest"] == scenes.ids_digest(keys)
                assert ref["source_digest"] == scenes.ids_digest(src)
                pos = train.read(asked, gt)
                labels = y | torch.as_tensor(pos[order], device=x.device)[:, None, None]
                assert labels.shape == y.shape
                for mode_loss in LOSSES:
                    arm = assignment + "_" + mode_loss
                    key = ns + arm
                    path = dest / "fit" / (key + ".json")
                    if path.exists():
                        before = load(path)
                        assert before["direct"] == digest(fixed)
                        assert before["input_masks"] == c.digest(labels)
                        gen.load_state(before, dest / "weights")
                        continue
                    ck, stats = c.fit(model, start, xy, x, labels, seed, mode_loss)
                    assert np.isfinite(stats["loss"]).all()
                    cut = q.calibrate(ck, cal)
                    results = {}
                    for t, (a, b, ids) in val.items():
                        if t == s:
                            continue
                        assert set(src).isdisjoint(ids)
                        z = pilot.predict(ck, a, False)
                        v, _ = area_rank.evaluate(z, b, np.ones_like(b), draws=0, budgets=(0.01,))
                        results[t] = dict(r1=v["cuts"]["0.01"]["r"], ap=v["ap"]["ap16"])
                    row = dict(
                        arm=arm,
                        assignment=assignment,
                        objective=mode_loss,
                        seed=seed,
                        source=s,
                        target="tutproxy",
                        view=mode,
                        base="real",
                        anchor=ref["anchor"],
                        source_digest=ref["source_digest"],
                        carrier_digest=ref["carrier_digest"],
                        state=stats["sha256"],
                        production=bank,
                        fit=stats,
                        source_val=cut,
                        queried=ref["queried"],
                        direct=digest(fixed),
                        input_masks=c.digest(labels),
                        val=results,
                        code=digest(__file__),
                    )
                    gen.store_state(ck, dest / "weights" / (row["state"] + ".pt"))
                    q.writeonce(path, row)
                    print(
                        key,
                        round(100 * np.mean([v["r1"] for v in results.values()]), 3),
                        flush=True,
                    )
                del labels
            del model, x, y


if __name__ == "__main__":
    run(*sys.argv[1:])
