"""Single-image reduction of the two insertion loss.
Use one parameter stream and the sharp symmetric separable minorants of the two agreement costs.
The minorant statement does not automatically extend to ratios with different denominators.
No destination data are used by the common model. No label on any carrier is read.
"""

from pathlib import Path
import json, time, argparse
import torch
import torch.nn.functional as F
import numpy as np
import anchors, material as m, paired_changes as c, contexts as q, generalize as gen
import intervention as it, scenes

MODES = (
    "one_conf",
    "one_direct",
    "one_pos",
    "one_entropy",
    "one_noratio",
    "one_nolog",
    "one_positive_ratio",
)


def single_edit(xx, base, seed=0, n=800, upper=2.7):
    """Draw the exact first parameter stream but build just one image, grid, distance and mask."""
    assert len(xx) == 64
    rng = np.random.default_rng(41106 + seed)
    bg = m.image_tensor(xx, "cuda")
    ids = it.epochs(len(xx), n, 70211 + seed)
    img = []
    label = []

    for b in range(0, n, 32):
        x = bg[ids[b : b + 32]]
        n1 = len(x)
        l = 2 * n1
        d = base[rng.integers(len(base), size=l)[:n1]]

        def dev(a):
            return torch.as_tensor(a, dtype=torch.float32, device="cuda")

        theta = rng.uniform(-np.pi, np.pi, l)
        mag = rng.uniform(0.58, 1.16, l)
        c = np.cos(theta) / mag
        s = np.sin(theta) / mag
        u, v = rng.uniform(-0.42, 0.42, (2, l))
        mat = dev(np.stack([c, s, u, -s, c, v], axis=1)).reshape(-1, 2, 3)[:n1]
        grid = F.affine_grid(mat, d.shape, align_corners=False)
        r = F.grid_sample(
            d, grid, mode="bilinear", padding_mode="border", align_corners=False
        ) * dev(mag[:n1]).view(-1, 1, 1, 1)
        outside = (grid.abs() - 1).relu().square().sum(3).sqrt() * 128
        r = (r.square() + outside[:, None].square()).sqrt()
        w = dev(np.exp(rng.uniform(np.log(0.68), np.log(upper), (l, 1, 1, 1)))[:n1])
        tau = dev(rng.uniform(0.14, 0.68, (l, 1, 1, 1))[:n1])
        core = r <= w
        alpha = ((w + 0.9 - r) / 1.5).clamp(0, 1) * tau

        v = (x * (1 - alpha)).mul_(255.0).round_().clamp_(0, 255).byte()
        img.append(v)
        label.append(core)
    return torch.cat(img), torch.cat(label)


def sums(x):
    return x.flatten(1).sum(1)


def point(z, a):
    return (F.softplus(-z) * a).sum() / a.sum().clamp_min(1)


def unary(z, a):
    p = z.sigmoid()
    u = (~a).float()
    log = -torch.logaddexp(2 * F.logsigmoid(z), 2 * F.logsigmoid(-z))
    agreement = (log * u).sum() / u.sum().clamp_min(1)
    hit = sums(p * a)
    err = sums(p * (1 - p) * u)
    miss = sums((1 - p) * a)
    upper = (1 - (hit + 1e-6) / (hit + 0.27 * err + 0.73 * miss + 1e-6)).mean()
    return 0.5 * agreement + 0.01 * point(z, a) + upper


def penalty(z, a, kind):
    if kind == "one_conf":
        return 2 * unary(z, a)
    if kind == "one_direct":
        return 2 * anchors.seg(z, a)
    if kind == "one_pos":
        return 2 * point(z, a)
    p = z.sigmoid()
    u = (~a).float()
    log = -torch.logaddexp(2 * F.logsigmoid(z), 2 * F.logsigmoid(-z))
    agreement = (log * u).sum() / u.sum().clamp_min(1)
    if kind == "one_entropy":
        # Familiar positive-only supervision plus binary Shannon entropy on unmarked sites.
        e = -p * F.logsigmoid(z) - (1 - p) * F.logsigmoid(-z)
        return 2 * point(z, a) + (e * u).sum() / u.sum().clamp_min(1)
    if kind == "one_noratio":
        return agreement + 0.02 * point(z, a)
    if kind == "one_nolog":
        return 2 * unary(z, a) - agreement
    if kind == "one_positive_ratio":
        hit = sums(p * a)
        miss = sums((1 - p) * a)
        t = (1 - (hit + 1e-6) / (hit + 0.73 * miss + 1e-6)).mean()
        return agreement + 0.02 * point(z, a) + 2 * t
    raise ValueError(kind)


def fit(
    net,
    initial,
    xy,
    x,
    y,
    seed,
    kind,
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
        obj = penalty(z, masks, kind)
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


def check(seed, carriers, base, view, x, y):
    old, target = c.shocks(carriers, base, seed)
    ref = old[:, 0].contiguous()
    assert torch.equal(old[:, 0], x) and torch.equal(target[:, 0], y)
    common = c.from_uint(old, view)[:, 0].contiguous()
    assert torch.equal(c.from_uint(ref, view), common)
    return dict(first_grid=c.digest(common), pair_grid=c.digest(old), pair_targets=c.digest(target))


def run(args):
    view = q.selected("qualify2.json")
    assert view == "hybrid"
    armset = args.arms.split(",")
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
            colour, target = single_edit(carriers, base, seed)
            input = c.from_uint(colour, view)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - t
            production = dict(
                full_rgb=c.digest(colour),
                targets=c.digest(target),
                inputs=c.digest(input),
                elapsed=elapsed,
            )
            if args.verify_first:
                audit = check(seed, carriers, base, view, colour, target)
                assert audit["first_grid"] == production["inputs"]
                assert audit["pair_grid"] == enrolled["production"]["full_rgb"]
                assert audit["pair_targets"] == enrolled["production"]["targets"]
                production["audit"] = audit
                print("verified", sid, seed, production["inputs"][:12], flush=True)
            del colour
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
                state, stats = fit(net, initial, xy, input, target, seed, mode)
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
            del input, target, initial
        del net, xy, base, cal
        torch.cuda.empty_cache()
    print("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="single")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--sources", default="01234")
    ap.add_argument("--arms", default="one_conf,one_direct")
    ap.add_argument("--verify-first", action="store_true")
    run(ap.parse_args())
