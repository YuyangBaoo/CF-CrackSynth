"""Development experiment on the original 64 carriers. Uses a separate label budget.
Estimate the VOI of a tile by its expected number of erroneous background labels
across exactly the two-view bank. Query the original annotation once per tile.
This module never opens an evaluation image outside the old validation splits.
"""

from pathlib import Path
import torch, numpy as np
from scipy.special import expit
import json, time, sys
import contexts as q, paired_changes as c, generalize as gen, anchors, scenes, material as m
import intervention as it, pilot, area_rank
from one_identity import digest, save, load

ARMS = "direct union union_self full whole random entropy top edits ignore pseudo confirmed real".split()


def panel(scores):
    # Twelve 16 x 16 tiles per image, deterministic stable rank including ties.
    k = scores.reshape(64, 16, 16, 16, 16).sum(axis=(2, 4), dtype=np.float64).reshape(64, -1)
    r = np.argsort(-k, axis=1, kind="stable")[:, :12]
    out = np.zeros((64, 256), dtype=bool)
    out[np.arange(64)[:, None], r] = True
    return out.reshape(64, 16, 16).repeat(16, axis=1).repeat(16, axis=2)


@torch.inference_mode()
def decisions(start, x, carrier, y, order, seed):
    teacher = m.model().cuda()
    teacher.load_state_dict(start)
    teacher.eval()
    sums = np.zeros((64, 256, 256), np.float64)
    times = np.zeros_like(sums, np.uint8)
    counts = np.zeros_like(times)
    sequence = np.repeat(order, 2)
    t = x.reshape(-1, *x.shape[2:])
    base = y.view(-1, 256, 256)
    for j in range(0, len(t), 16):
        batch = t[j : j + 16]
        val = teacher(batch.float() / 255)[:, 0].sigmoid().cpu().numpy()
        obs = (~base[j : j + 16]).cpu().numpy()
        for g, pred, allowed in zip(sequence[j : j + 16], val, obs):
            sums[g] += pred * allowed
            times[g] += allowed
            counts[g] += 1
    assert counts.min() >= 24 and counts.max() <= 26
    raw = pilot.predict(start, carrier)
    rng = np.random.default_rng(918789 + seed)
    full = np.zeros_like(raw, dtype=bool)
    full[rng.choice(64, 3, replace=False)] = True
    exposed = {
        "whole": full,
        "random": panel(rng.random((64, 16, 16)).repeat(16, axis=1).repeat(16, axis=2)),
        "top": panel(raw),
        "entropy": panel(raw * (1 - raw)),
        "edits": panel(sums),
    }
    assert all(int(v.sum()) == 196608 for v in exposed.values())
    # This label-free control interpolates only over unoccluded copies.
    pseudo = np.where(times > 0, sums / np.maximum(times, 1), raw) > 0.5
    return exposed, pseudo, times


def read(qry, ref):
    assert qry.dtype == np.bool_
    x = np.zeros(qry.shape, bool)
    x[qry] = ref[qry]
    return x


def learning(net, start, xy, x, y, order, raw, budget, pseudo, ref, seed, arm):
    holes = None
    targets = y
    view = x
    if arm in ("direct", "union", "union_self"):
        return c.fit(net, start, xy, x, y, seed, arm)

    def rep(a):
        return torch.as_tensor(a[order], device=x.device)[:, None, None].expand(-1, 2, -1, -1, -1)

    if arm == "full":
        targets = y | rep(ref)
    else:
        mask = budget[arm] if arm in budget else budget["edits"]
        obj = pseudo & mask if arm == "pseudo" else read(mask, ref)
        if arm == "ignore":
            # Only trusted positives are removed from background.
            holes = rep(obj) & (~y)
        elif arm == "real":
            view = torch.as_tensor(raw[order].transpose(0, 3, 1, 2).copy(), device=x.device)[
                :, None
            ].expand(-1, 2, -1, -1, -1)
            holes = ~rep(mask)
            targets = rep(obj)
        else:
            targets = y | rep(obj)
            if arm == "confirmed":
                holes = ~(rep(mask) | y)
    if holes is None:
        return c.fit(net, start, xy, view, targets, seed, "direct")
    else:
        prior = c.objective
        offset = 0

        def fn(z1, z2, a, b, mode, rng, extent=None, safe=None):
            nonlocal offset
            valid = ~holes[offset : offset + len(a)]
            offset += len(a)
            assert valid[:, 0].shape == a.shape
            return anchors.seg(z1, a, valid[:, 0]) + anchors.seg(z2, b, valid[:, 1])

        c.objective = fn
        try:
            result = c.fit(net, start, xy, view, targets, seed, "direct")
            assert offset == len(y)
        finally:
            c.objective = prior
        return result


def run(dest, source_ids, seeds="0", options=None):
    dest = Path(dest)
    dest.mkdir(exist_ok=True)
    arms = ARMS if options is None else options.split(",")
    assert set(arms) <= set(ARMS)
    keys, rgb = q.support("tutproxy")
    assert len(keys) == 64
    with np.load("truth_tut14.npz", allow_pickle=False) as z:
        assert keys == z["ids"].tolist() and z["rgb"].item() == c.digest(rgb)
        gt = z["label"]
        assert gt.dtype == bool and gt.sum() == 127397
    mode = q.selected("qualify2.json")
    carriers = c.from_uint(rgb, mode, True)
    val = {}
    for t in q.D:
        valkeys, (a, b) = q.cache(t, "val", True)
        assert set(keys).isdisjoint(valkeys)
        val[t] = (c.from_uint(a, mode, True), b.astype("u1"), valkeys)
    for sid in source_ids:
        s = q.D[int(sid)]
        src, xy = q.cache(s, "train", True)
        cal = q.calibration_set(s, mode)
        assert not set(keys).intersection(src)
        edt = c.basis(xy[1])
        for seed in map(int, seeds):
            anchors.setup(seed)
            start = q.start(s, seed)
            ns = sid + "_" + str(seed) + "_"
            model = m.model()
            full, y = c.shocks(rgb, edt, seed)
            x = c.from_uint(full, mode)
            order = it.epochs(64, len(x), 70211 + seed)
            old = load(Path("common/fit") / (ns + "direct.json"))
            assert old["anchor"] == anchors.state_hash(start)
            assert old["source_digest"] == scenes.ids_digest(src) and old[
                "carrier_digest"
            ] == scenes.ids_digest(keys)
            bank = dict(full_rgb=c.digest(full), inputs=c.digest(x), targets=c.digest(y))
            assert all(old["production"][a] == h for a, h in bank.items())
            del full
            tiles, pseudo, times = decisions(start, x, carriers, y, order, seed)
            for arm in arms:
                key = ns + arm
                f = dest / "fit" / (key + ".json")
                if f.is_file():
                    r = load(f)
                    assert r["production"] == bank and r["arm"] == arm
                    gen.load_state(r, dest / "weights")
                    continue
                ck, stats = learning(
                    model, start, xy, x, y, order, carriers, tiles, pseudo, gt, seed, arm
                )
                out = q.calibrate(ck, cal)
                assert np.isfinite(stats["loss"]).all()
                # Only after training, quantify actual annotation and omission burden.
                if arm in ("direct", "union", "union_self", "pseudo"):
                    asked = np.zeros_like(gt)
                elif arm == "full":
                    asked = np.ones_like(gt)
                else:
                    asked = tiles.get(arm, tiles["edits"])
                info = dict(
                    labelled=int(asked.sum()),
                    ids=c.digest(asked),
                    exposed_native=int((gt & asked).sum()),
                    total=int(gt.sum()),
                    total_reuse=int(times[gt].sum()),
                    exposed_reuse=int(times[gt & asked].sum()),
                    overlap_top=int((asked & tiles["top"]).sum()),
                    overlap_whole=int((asked & tiles["whole"]).sum()),
                    photographs=int(asked.any((1, 2)).sum()),
                )
                res = {}
                for t, (a, b, ids) in val.items():
                    if t == s:
                        continue
                    assert set(src).isdisjoint(ids)
                    z = pilot.predict(ck, a, False)
                    v, _ = area_rank.evaluate(z, b, np.ones_like(b), draws=0, budgets=(0.01,))
                    res[t] = dict(r1=v["cuts"]["0.01"]["r"], ap=v["ap"]["ap16"])
                row = dict(
                    arm=arm,
                    seed=seed,
                    source=s,
                    target="tutproxy",
                    view=mode,
                    base="real",
                    anchor=old["anchor"],
                    source_digest=old["source_digest"],
                    carrier_digest=old["carrier_digest"],
                    state=stats["sha256"],
                    production=bank,
                    fit=stats,
                    source_val=out,
                    queried=info,
                    val=res,
                    code=digest(__file__),
                )
                gen.store_state(ck, dest / "weights" / (row["state"] + ".pt"))
                q.writeonce(f, row)
                print(
                    key,
                    round(100 * np.mean([v["r1"] for v in res.values()]), 3),
                    info["labelled"],
                    info["exposed_native"],
                    round(stats["sec"], 1),
                    flush=True,
                )
            del model, x, y


if __name__ == "__main__":
    run(*sys.argv[1:])
