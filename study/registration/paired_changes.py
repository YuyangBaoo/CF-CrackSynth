"""Registered, ordered change supervision. Requires the frozen study core on PYTHONPATH.
This module never reads target masks, validation or test objects. One input image at inference.
"""

from __future__ import annotations
import hashlib
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt as edt
from skimage.morphology import skeletonize
import anchors, intervention as it, material as m


def choose(ids, arr):
    """A deterministic, label-free draw from training imagery. The same names are used for all sources."""
    assert len(ids) == len(arr) and len(set(ids)) == len(ids) and len(ids) >= 64
    pick = sorted(range(len(ids)), key=lambda i: m.sid("pairs/dec30/" + ids[i]))[:64]
    return [ids[i] for i in pick], arr[pick]


def digest(x):
    h = hashlib.sha256()
    if isinstance(x, np.ndarray):
        h.update(np.ascontiguousarray(x).view("u1"))
    else:
        for z in x.split(32):
            h.update(z.contiguous().cpu().numpy().view("u1"))
    return h.hexdigest()


def close(g, r):
    h = F.max_pool2d(F.pad(g, (r,) * 4, mode="reflect"), 2 * r + 1, 1)
    return -F.max_pool2d(F.pad(-h, (r,) * 4, mode="reflect"), 2 * r + 1, 1)


def rep(x, k):
    if k == "hybrid":
        import multirange

        return dict(multirange.representations(x.contiguous(), ["hybrid"]))["hybrid"]
    if k == "rgb":
        return x
    g = x.mean(1, True)
    if k == "top":
        a = (close(g, 1) + 0.8 * close(g, 3) + 0.5 * close(g, 6)) / 2.3
        h = 0.60 - 1.5 * (a - g)
    else:
        raise ValueError(k)
    return h.clamp(0, 1).expand(-1, 3, -1, -1)


def from_uint(x, k, as_rgb=False):
    if k == "rgb":
        return x
    if as_rgb:
        x = x.transpose(0, 3, 1, 2)
    shape = x.shape
    z = torch.as_tensor(x, device="cuda").reshape(-1, *shape[-3:])
    a = torch.cat(
        [
            rep(z[j : j + 32].float().div_(255), k).mul(255).round().byte()
            for j in range(0, len(z), 32)
        ]
    ).view(shape)
    return np.ascontiguousarray(a.permute(0, 2, 3, 1).cpu().numpy()) if as_rgb else a


def basis(msks):
    return torch.as_tensor(
        np.stack([edt(~skeletonize(np.ascontiguousarray(k))) for k in msks if k.any()]),
        device="cuda",
        dtype=torch.float32,
    )[:, None]


def shocks(xx, base, seed=0, n=800, keep=False, upper=2.7, with_support=False):
    """Generate exactly n pairs, holding one carrier fixed within every pair.
    The second view can also remain untreated in the one-trace control.
    """
    assert len(xx) == 64
    rng = np.random.default_rng(41106 + seed)
    bg = m.image_tensor(xx, "cuda")
    ids = it.epochs(len(xx), n, 70211 + seed)
    img = []
    label = []
    extent = []
    for b in range(0, n, 32):
        x = bg[ids[b : b + 32]].repeat(2, 1, 1, 1)
        l = len(x)
        d = base[rng.integers(len(base), size=l)]

        def dev(a):
            return torch.as_tensor(a, dtype=torch.float32, device="cuda")

        theta = rng.uniform(-np.pi, np.pi, l)
        mag = rng.uniform(0.58, 1.16, l)
        c = np.cos(theta) / mag
        s = np.sin(theta) / mag
        u, v = rng.uniform(-0.42, 0.42, (2, l))
        mat = dev(np.stack([c, s, u, -s, c, v], axis=1)).reshape(-1, 2, 3)
        grid = F.affine_grid(mat, d.shape, align_corners=False)
        r = F.grid_sample(
            d, grid, mode="bilinear", padding_mode="border", align_corners=False
        ) * dev(mag).view(-1, 1, 1, 1)
        outside = (grid.abs() - 1).relu().square().sum(3).sqrt() * 128
        r = (r.square() + outside[:, None].square()).sqrt()
        w = dev(np.exp(rng.uniform(np.log(0.68), np.log(upper), (l, 1, 1, 1))))
        tau = dev(rng.uniform(0.14, 0.68, (l, 1, 1, 1)))
        core = r <= w
        alpha = ((w + 0.9 - r) / 1.5).clamp(0, 1) * tau
        if keep:
            alpha[l // 2 :] = 0
            core[l // 2 :] = False
        v = (x * (1 - alpha)).mul_(255.0).round_().clamp_(0, 255).byte()
        img.append(torch.stack(v.chunk(2), 1))
        label.append(torch.stack(core.chunk(2), 1))
        if with_support:
            extent.append(torch.stack((alpha > 0).chunk(2), 1))
    if with_support:
        return torch.cat(img), torch.cat(label), torch.cat(extent)
    return torch.cat(img), torch.cat(label)


def assignment(b, rng, block=0, support=None):
    """Uniformly permute locations in each image, preserving the second injection.
    A random ordering in a stratum and a fixed enumeration give a uniform bijection.
    A local control restricts the same operation to blocks.
    """
    rows, _, h, w = b.shape
    n = h * w
    key = b.reshape(rows, n).long()
    if support is not None:
        key = key + support.reshape(rows, n).long()
    fixed = torch.arange(n, device=b.device)
    if block:
        assert h % block == 0 and w % block == 0
        tiles = (fixed // w // block) * (w // block) + (fixed % w // block)
        key = key + tiles[None, :] * (3 if support is not None else 2)
    order = torch.randperm(n * rows, generator=rng, device=b.device).view(rows, n)
    origin = (key * (n * rows) + order).argsort(1)
    slot = (key * n + fixed).argsort(1)
    return torch.empty_like(slot).scatter_(1, slot, origin)


def reindex(z, idx):
    return z.flatten(1).gather(1, idx).reshape_as(z)


def disagreement(s, t):
    i = (s * t).sum((1, 2, 3))
    l = (s * (1 - t)).sum((1, 2, 3))
    r = (t * (1 - s)).sum((1, 2, 3))
    return (1 - (i + 1e-6) / (i + 0.27 * l + 0.73 * r + 1e-6)).mean()


def union_loss(z1, z2, a, b, mode, rng, extent=None):
    """Feasible labels under union with arbitrary unknown native pixels. No imposed negative on the other view.
    This is a partial-label loss. It has a trivial all-foreground minimizer on its own.
    """
    if mode in ("union_shuffle", "union_local"):
        z2 = reindex(z2, assignment(b, rng, 16 if mode == "union_local" else 0))
    elif mode == "union_shuffle_masked":
        z2 = reindex(z2, assignment(b, rng, support=extent[:, 1]))
    elif mode not in (
        "union",
        "union_nolog",
        "union_noratio",
        "union_pos",
        "union_nopoint",
        "union_masked",
        "union_single",
        "union_kl",
        "union_fixed",
    ):
        raise ValueError(mode)
    p, q = z1.sigmoid(), z2.sigmoid()
    u = (~a & ~b).float()
    if mode in ("union_masked", "union_shuffle_masked"):
        u = (~extent[:, 0] & ~extent[:, 1]).float()
    log_same = torch.logaddexp(
        F.logsigmoid(z1) + F.logsigmoid(z2), F.logsigmoid(-z1) + F.logsigmoid(-z2)
    )
    equal = -(log_same * u).sum() / u.sum().clamp_min(1)
    point = (F.softplus(-z1) * a).sum() / a.sum().clamp_min(1) + (
        F.softplus(-z2) * b
    ).sum() / b.sum().clamp_min(1)

    def one(s, t, y):
        axes = (1, 2, 3)
        hit = (s * y).sum(axes)
        miss = ((1 - s) * y).sum(axes)
        contrad = (s * (1 - t) * u).sum(axes)
        return (1 - (hit + 1e-6) / (hit + 0.27 * contrad + 0.73 * miss + 1e-6)).mean()

    if mode == "union_noratio":
        return equal + 0.01 * point
    if mode == "union_pos":
        return point
    if mode == "union_nopoint":
        point = 0.0
    if mode == "union_kl":
        equal = 0.5 * ((p - q) * (z1 - z2) * u).sum() / u.sum().clamp_min(1)
    if mode == "union_nolog":
        equal = 0.0
    return equal + 0.01 * point + one(p, q, a) + one(q, p, b)


def objective(z1, z2, a, b, mode, rng, extent=None, safe=None):
    """Images, logits, ordered targets and update counts coincide across paired controls."""
    if mode.startswith("union"):
        return union_loss(z1, z2, a, b, mode, rng, extent)
    if mode in ("direct_masked", "direct_screened"):
        k1 = ~extent[:, 0]
        k2 = ~extent[:, 1]
        if mode == "direct_screened":
            k1, k2 = k1 & safe, k2 & safe
        return anchors.seg(z1, a, k1 | a) + anchors.seg(z2, b, k2 | b)
    if mode in ("direct", "direct_fixed"):
        return anchors.seg(z1, a) + anchors.seg(z2, b)
    if mode in ("shuffle", "local"):
        z2 = reindex(z2, assignment(b, rng, 16 if mode == "local" else 0))
    elif mode == "cross":
        # Both image and mask leave together. Secondary diagnostic only.
        z2 = z2.roll(1, 0)
        b = b.roll(1, 0)
    elif mode not in ("change", "unsigned", "no_agreement", "no_point", "one_trace"):
        raise ValueError(mode)
    p, q = z1.sigmoid(), z2.sigmoid()
    u = (~a & ~b).float()
    log_same = torch.logaddexp(
        F.logsigmoid(z1) + F.logsigmoid(z2), F.logsigmoid(-z1) + F.logsigmoid(-z2)
    )
    equal = -(log_same * u).sum() / u.sum().clamp_min(1)
    point = 0
    for j, k, v, w in [(z1, z2, a, b), (z2, z1, b, a)]:
        pos = (F.softplus(-j) * v).sum() / v.sum().clamp_min(1)
        neg = (F.softplus(k) * (v & ~w)).sum() / (v & ~w).sum().clamp_min(1)
        point = point + pos + neg
    x, y = a.float(), b.float()
    if mode == "unsigned":
        return equal + 0.01 * point + 2 * disagreement(p * (1 - q) + q * (1 - p), (a ^ b).float())
    if mode == "no_agreement":
        equal = 0.0
    if mode == "no_point":
        point = 0.0
    return (
        equal
        + 0.01 * point
        + disagreement(p * (1 - q), x * (1 - y))
        + disagreement(q * (1 - p), y * (1 - x))
    )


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
    extent=None,
    safe=None,
):
    """Fit the source copy. x and y contain the two rendered views and their injection masks only."""
    anchors.setup(seed)
    net.load_state_dict(initial, strict=True)
    net.cuda().train()
    for layer in net.modules():
        if isinstance(layer, torch.nn.modules.batchnorm._BatchNorm):
            layer.eval()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    src, tgt = anchors.data_tensors(*xy, "cuda")
    ids = it.epochs(len(src), steps * batch, 50007 + seed).reshape(steps, batch)
    rng = torch.Generator(device=x.device).manual_seed(513058 + seed)
    history = []
    assert (
        len(x) == len(y) == steps * batch
        and x.shape[1:] == (2, 3, 256, 256)
        and y.shape[1:] == (2, 1, 256, 256)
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
        logits = net(canvas.transpose(0, 1).reshape(-1, 3, 256, 256).contiguous().float() / 255.0)
        z1, z2 = logits.chunk(2)
        a, b = masks.unbind(1)
        rng_slice = slice(j * batch, (j + 1) * batch)
        obj = objective(
            z1,
            z2,
            a,
            b,
            kind,
            rng,
            extent=extent[rng_slice] if extent is not None else None,
            safe=safe[rng_slice] if safe is not None else None,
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
