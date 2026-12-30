"""Matched one-view controls, defined before acquiring the new data.
Support replay and frozen teacher filtering are fixed preprocessing steps.
The nnPU loss is a clipped descriptive baseline using a source prevalence proxy.
No carrier annotations, external images or target statistics are used.
"""

from pathlib import Path
import json, time, argparse
import torch
import torch.nn.functional as F
import numpy as np
import anchors, material as m, paired_changes as c, contexts as q, generalize as gen
import intervention as it, scenes, one_view as solo

MODES = ("one_band", "one_screened", "one_shannon", "one_pu")


def control_penalty(z, a, kind, valid, rho):
    if kind == "one_direct":
        return 2 * anchors.seg(z, a)
    if kind in ("one_screened", "one_band"):
        return 2 * anchors.seg(z, a, valid)
    if kind == "one_pu":
        pos = solo.point(z, a)
        neg = (F.softplus(z) * a).sum() / a.sum().clamp_min(1)
        return 2 * (rho * pos + (F.softplus(z).mean() - rho * neg).relu())
    if kind == "one_shannon":
        p = z.sigmoid()
        u = (~a).float()
        e = -p * F.logsigmoid(z) - (1 - p) * F.logsigmoid(-z)
        v = (e * u).sum() / u.sum().clamp_min(1)
        hit = solo.sums(p * a)
        miss = solo.sums((1 - p) * a)
        err = solo.sums(p * (1 - p) * u)
        ratio = (1 - (hit + 1e-6) / (hit + 0.27 * err + 0.73 * miss + 1e-6)).mean()
        return v + 0.02 * solo.point(z, a) + 2 * ratio
    raise ValueError(kind)


def fit(
    net,
    initial,
    xy,
    x,
    y,
    seed,
    kind,
    valid,
    rho,
    steps=100,
    batch=8,
    lr=5e-5,
    weight=0.2,
):
    """100 matched source batches with one synthetic view per item."""
    anchors.setup(seed)
    net.load_state_dict(initial, strict=True)
    net.cuda().train()
    for layer in net.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    src, tgt = anchors.data_tensors(*xy, "cuda")
    ids = it.epochs(len(src), steps * batch, 50007 + seed).reshape(steps, batch)

    history = []
    assert (
        len(x) == len(y) == steps * batch
        and x.shape[1:] == (3, 256, 256)
        and y.shape[1:] == (1, 256, 256)
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for j, k in enumerate(ids):
        opt.zero_grad(set_to_none=True)
        ix = torch.as_tensor(k, device="cuda")
        ls = anchors.seg(net(src.index_select(0, ix)), tgt.index_select(0, ix))
        canvas = x[j * batch : (j + 1) * batch]
        masks = y[j * batch : (j + 1) * batch]
        z = net(canvas.float() / 255.0)
        obj = control_penalty(
            z, masks, kind, valid[j * batch : (j + 1) * batch] if valid is not None else None, rho
        )
        loss = ls + weight * obj
        loss.backward()
        opt.step()
        history.append(torch.stack([ls.detach(), obj.detach()]))
    h = torch.stack(history).cpu().numpy()
    assert np.isfinite(h).all()
    sec = time.perf_counter() - t0
    state = anchors.cp(net)
    assert all(
        torch.equal(state[k], v)
        for k, v in initial.items()
        if k.endswith(("running_mean", "running_var", "num_batches_tracked"))
    )
    return state, dict(
        sec=sec,
        steps=steps,
        lr=lr,
        batch=batch,
        loss=h.mean(0).tolist(),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
        sha256=anchors.state_hash(state),
    )


def run(args):
    view = q.selected("qualify2.json")
    assert view == "hybrid"
    armset = list(MODES)
    assert set(armset) <= set(MODES)
    keys, carriers = q.support("tutproxy")
    ids = scenes.ids_digest(keys)
    dst = Path(args.out)
    dst.mkdir(exist_ok=True, parents=True)
    for sid in args.sources:
        s = m.D[int(sid)]
        src, xy = q.cache(s, "train", True)
        assert not set(keys) & set(src)
        base = c.basis(xy[1])
        cal = q.calibration_set(s, view)
        net = m.model()
        teacher = q.start(s, 0)
        probabilities = scenes.get_preds(teacher, carriers, True, "cuda")
        safe = torch.as_tensor(np.stack([scenes.safe(v) for v in probabilities]), device="cuda")[
            :, None
        ]
        assert safe.dtype == torch.bool and safe.shape == (64, 1, 256, 256)
        pi_source = float(np.mean(xy[1]))
        assert 0 < pi_source < 1
        for seed in map(int, args.seeds):
            anchors.setup(seed)
            initial = q.start(s, seed)
            anchor = anchors.state_hash(initial)
            f = Path("common/fit") / f"{sid}_{seed}_union.json"
            enrolled = json.loads(f.read_bytes())
            assert (anchor, ids, scenes.ids_digest(src)) == (
                enrolled["anchor"],
                enrolled["carrier_digest"],
                enrolled["source_digest"],
            )
            torch.cuda.synchronize()
            t = time.monotonic()
            colour, target = solo.single_edit(carriers, base, seed)
            input = c.from_uint(colour, view)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t
            production = dict(
                full_rgb=c.digest(colour),
                targets=c.digest(target),
                inputs=c.digest(input),
                elapsed=elapsed,
            )
            # Reconstruct support for the band and screening comparisons only. No second prediction.
            pair, core, extent = c.shocks(carriers, base, seed, with_support=True)
            assert torch.equal(pair[:, 0], colour) and torch.equal(core[:, 0], target)
            assert (
                c.digest(pair) == enrolled["production"]["full_rgb"]
                and c.digest(core) == enrolled["production"]["targets"]
            )
            assert c.digest(extent) == enrolled["production"]["support"]
            first_extent = extent[:, 0].contiguous()
            assert not (target & ~first_extent).any()
            audit = dict(
                first_grid=production["inputs"],
                pair_grid=c.digest(pair),
                pair_targets=c.digest(core),
            )
            production["audit"] = audit
            del pair, core, extent, colour
            keys = it.epochs(64, len(input), 70211 + seed)
            elig = safe[keys]
            ref = json.loads(
                (Path("common/fit") / f"{sid}_{seed}_direct_screened.json").read_bytes()
            )
            assert abs(float(elig.float().mean()) - ref["eligible"]) < 1e-7
            truth = json.loads((dst / "fit" / f"{sid}_{seed}_one_direct.json").read_bytes())
            assert all(
                production[k] == truth["production"][k]
                for k in ("targets", "inputs", "full_rgb", "audit")
            )
            pi_a = float(target.float().mean())
            pi = pi_a + (1 - pi_a) * pi_source
            print("verified", sid, seed, round(pi, 6), flush=True)
            if args.replay:
                replica, _ = fit(net, initial, xy, input, target, seed, "one_direct", None, pi)
                assert anchors.state_hash(replica) == truth["state"]
                del replica
                print("exact Direct", sid, seed, flush=True)
            valid = None
            for mode in armset:
                out = dst / "fit" / f"{sid}_{seed}_{mode}.json"
                if out.exists():
                    row = json.loads(out.read_bytes())
                    assert (
                        row["production"]["inputs"] == production["inputs"]
                        and row["production"]["targets"] == production["targets"]
                    )
                    gen.load_state(row, dst / "weights")
                    continue
                valid = None
                if mode == "one_band":
                    valid = (~first_extent) | target
                if mode == "one_screened":
                    valid = ((~first_extent) & elig) | target
                diagnostic = dict(
                    source=pi_source,
                    inserted=pi_a,
                    assumed=pi,
                    valid=c.digest(valid) if valid is not None else None,
                )
                state, stats = fit(net, initial, xy, input, target, seed, mode, valid, pi)
                point = q.calibrate(state, cal)
                row = dict(
                    source=s,
                    target="tutproxy",
                    seed=seed,
                    arm=mode,
                    view=view,
                    base="real",
                    anchor=anchor,
                    carrier_digest=ids,
                    source_digest=scenes.ids_digest(src),
                    fit=stats,
                    state=stats["sha256"],
                    source_val=point,
                    production=production,
                    check=diagnostic,
                )
                gen.store_state(state, dst / "weights" / (row["state"] + ".pt"))
                q.writeonce(out, row)
                print(
                    out.stem,
                    row["state"][:14],
                    round(stats["sec"], 2),
                    round(stats["peak_gib"], 2),
                    flush=True,
                )
                del state
            del input, target, initial, valid, elig, first_extent
        del net, xy, base, cal, safe, teacher, probabilities
        torch.cuda.empty_cache()
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="single")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--sources", default="01234")
    ap.add_argument("--replay", action="store_true")
    run(ap.parse_args())
