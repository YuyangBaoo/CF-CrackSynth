"""Oracle-only diagnostic. This is the only fitting script here that opens TUT references.
The mainstream paired, direct and single-view scripts do not import it. All diagnostic
labels, models and results stay in their own directory.
"""

from pathlib import Path
import sys, json, time, argparse
import numpy as np, torch
import anchors, material as m, paired_changes as c, contexts as q, generalize as gen
import intervention as it, scenes, one_view as solo, latent_audit as audit


def load(f):
    return json.loads(Path(f).read_bytes())


def maskset(mask, y, seed):
    # Generate both views together so that every first view reuses the same controls.
    n, w = mask.shape[:2]
    assert w == 2 and len(y) == n
    original = np.asarray(mask.cpu().numpy()).reshape(n, w, -1)
    missing = y.reshape(n, 1, -1) & ~original
    area = np.zeros_like(missing)
    shifted = np.zeros_like(missing)
    rng = np.random.default_rng(91871031 + seed)
    scroll = np.random.default_rng(91871833 + seed)
    for j in range(n):
        for k in (0, 1):
            ids = np.flatnonzero(~original[j, k])
            nr = np.count_nonzero(missing[j, k])
            if len(ids) == 0:
                assert nr == 0
                continue
            area[j, k, rng.choice(ids, size=nr, replace=False)] = True
            values = missing[j, k, ids]
            shifted[j, k, ids] = np.roll(values, int(scroll.integers(len(ids))))
    out = {}
    summary = {}
    for a, num in (("native", missing), ("random", area), ("shift", shifted)):
        assert np.array_equal(missing.sum(2), num.sum(2)) and not np.any(original & num)
        h = num.reshape(mask.shape)
        out[a] = torch.from_numpy(h).to(mask.device)
        summary[a] = dict(
            identity=c.digest(h),
            first=c.digest(h[:, 0]),
            n=num.sum((0, 2)).tolist(),
            wrong_removed=(num & missing).sum((0, 2)).tolist(),
        )
    out["complete"] = out["native"]
    return out, summary


def fitdiag(net, init, xy, x, y, seed, stream, assignment):
    views = int(stream == "two") + 1
    prior = c.objective
    unary = solo.penalty
    i = 0

    def term(z, m, group):
        if name == "complete":
            return anchors.seg(z, m | group)
        return anchors.seg(z, m, ~group)

    def two(z, q, a, b, tag, rng, extent=None, safe=None):
        nonlocal i
        assert tag == "diagnostic" and z.shape == q.shape == a.shape == b.shape
        keep = stream_mask[i : i + len(z)]
        i += len(z)
        return term(z, a, keep[:, 0]) + term(q, b, keep[:, 1])

    def one(z, a, tag):
        nonlocal i
        assert tag == "diagnostic" and z.shape == a.shape
        keep = stream_mask[i : i + len(z)]
        i += len(z)
        return 2 * term(z, a, keep[:, 0])

    name, stream_mask = assignment
    try:
        if views == 2:
            c.objective = two
            res = c.fit(net, init, xy, x, y, seed, "diagnostic")
        else:
            solo.penalty = one
            res = solo.fit(
                net, init, xy, x[:, 0].contiguous(), y[:, 0].contiguous(), seed, "diagnostic"
            )
    finally:
        c.objective = prior
        solo.penalty = unary
    assert i == len(x)
    return res


def run(args):
    dest = Path(args.out)
    dest.mkdir(exist_ok=True)
    keys, rgb, gt = audit.native("tutproxy", args.archive)
    assert len(keys) == 64 and np.all(gt.any((1, 2))) and gt.sum() == 127397
    ids = scenes.ids_digest(keys)
    view = q.selected("qualify2.json")
    for s in args.sources:
        source = m.D[int(s)]
        src, xy = q.cache(source, "train", True)
        assert not set(src) & set(keys)
        net = m.model()
        cal = q.calibration_set(source, view)
        edt = c.basis(xy[1])
        for seed in map(int, args.seeds):
            prefix = f"{s}_{seed}_"
            arms = [
                (h, j)
                for h in args.views.split(",")
                for j in ("native", "random", "shift", "complete")
            ]
            if all((dest / "fit" / (prefix + h + "_" + j + ".json")).exists() for h, j in arms):
                continue
            anchors.setup(seed)
            anchor = q.start(source, seed)
            initial = anchors.state_hash(anchor)
            full, y = c.shocks(rgb, edt, seed)
            x = c.from_uint(full, view)
            steps = it.epochs(64, len(x), 70211 + seed)
            old = load(Path("common/fit") / (prefix + "direct.json"))
            assert (
                initial == old["anchor"]
                and ids == old["carrier_digest"]
                and old["source_digest"] == scenes.ids_digest(src)
            )
            trial = dict(inputs=c.digest(x), targets=c.digest(y), full_rgb=c.digest(full))
            assert all(v == old["production"][k] for k, v in trial.items())
            first = dict(
                inputs=c.digest(x[:, 0]), targets=c.digest(y[:, 0]), full_rgb=c.digest(full[:, 0])
            )
            del full
            arms1 = "one" in args.views.split(",")
            if arms1:
                single = load(Path("single/fit") / (prefix + "one_direct.json"))
                assert initial == single["anchor"] and all(
                    v == single["production"][k] for k, v in first.items()
                )
            if args.replay:
                ck, _ = c.fit(net, anchor, xy, x, y, seed, "direct")
                assert anchors.state_hash(ck) == old["state"]
                print("verified two-view Direct", old["state"][:14], flush=True)
                if arms1:
                    ck, _ = solo.fit(
                        net,
                        anchor,
                        xy,
                        x[:, 0].contiguous(),
                        y[:, 0].contiguous(),
                        seed,
                        "one_direct",
                    )
                    assert anchors.state_hash(ck) == single["state"]
                    print("verified one-view Direct", single["state"][:14], flush=True)
            masks, checks = maskset(y, gt[steps], seed)
            print(
                "balanced",
                prefix,
                checks["native"]["n"],
                "random retained wrong",
                (np.array(checks["native"]["n"]) - checks["random"]["wrong_removed"]).tolist(),
                flush=True,
            )
            for stream, rule in arms:
                mode = stream + "_" + rule
                path = dest / "fit" / (prefix + mode + ".json")
                h = first if stream == "one" else trial
                if path.exists():
                    row = load(path)
                    assert row["audit"] == checks and row["production"] == h and row["arm"] == mode
                    gen.load_state(row, dest / "weights")
                    continue
                state, stats = fitdiag(net, anchor, xy, x, y, seed, stream, (rule, masks[rule]))
                assert np.isfinite(stats["loss"]).all()
                r = dict(
                    source=source,
                    target="tutproxy",
                    seed=seed,
                    view=view,
                    arm=mode,
                    base="real",
                    anchor=initial,
                    carrier_digest=ids,
                    source_digest=scenes.ids_digest(src),
                    production=h,
                    fit=stats,
                    state=stats["sha256"],
                    source_val=q.calibrate(state, cal),
                    audit=checks,
                    controlled_native="TUT masks opened for controlled label intervention only",
                )
                gen.store_state(state, dest / "weights" / (r["state"] + ".pt"))
                q.writeonce(path, r)
                print(
                    path.stem,
                    stats["sha256"][:14],
                    round(stats["sec"], 2),
                    round(stats["peak_gib"], 2),
                    flush=True,
                )
                del state
            del x, y, masks, anchor
            torch.cuda.empty_cache()
        del net, xy, cal, edt
    print("done")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="labels")
    p.add_argument("--seeds", default="0")
    p.add_argument("--sources", default="0")
    p.add_argument("--views", default="two,one")
    p.add_argument("--archive", required=True)
    p.add_argument("--replay", action="store_true")
    run(p.parse_args())
