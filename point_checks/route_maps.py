"""Eight shared prompt contexts for 128 independent sampling strata.

All masks below are defined on the image grid. The stratum assigned to each
prediction determines both the large prompt context and which response is
removed when aggregating signed point evidence. No target masks enter here.
"""

import numpy as np
import torch

from . import fixed_count, prediction, sam_train
from .audit import quantize
from .context_bank import planes
from .files import seq
from .network import distances, look, pool, signs

K = 128
B = 8
NAMES = ("head", "all", "eight", "single", "omit", "drop", "return")


def group_access(k, b, device):
    if k % b:
        raise ValueError("Unbalanced routing")
    g = torch.arange(k, device=device)
    return g.expand(b, -1)[g[None] % b != torch.arange(b, device=device)[:, None]].reshape(
        b, -1
    )


def embed(encoder, rgb):
    encoder.set_image_batch([np.ascontiguousarray(item) for item in rgb])
    a = encoder._features
    return [a["image_embed"], *a["high_res_feats"]]


def context(model, net, features, z, c, t, b, batch=24):
    """b=0 passes all points (ordinary, non-audited map)."""
    n, k = c.shape
    device = z.device
    if b:
        subsets = group_access(k, b, device)
    else:
        subsets = torch.arange(k, device=device).view(1, k)
    m = len(subsets)
    result = []
    for sl in seq(n * m, batch):
        task = torch.arange(sl.start, sl.stop, device=device)
        i = task // m
        choose = subsets[task % m]
        clicks = c[i[:, None], choose]
        labels = t[i[:, None], choose]
        prompts = sam_train.inputs(model, z[i], clicks, labels)
        feats = [a.index_select(0, i) for a in features]
        result.append(sam_train.decode(net, feats, prompts))
    return torch.cat(result).reshape(n, m, 256, 256)


def gather(t, gr):
    return t.flatten(2).gather(1, gr[:, None]).reshape(len(t), 256, 256)


def correct(nets, raw, f, c, strata):
    """Every returned query receives one of b contexts and at most k-1 replies."""
    n, b = raw.shape[:2]
    k = c.cell.size(1)
    by_key = torch.arange(k, device=f.device)
    assert k % b == 0
    result = {name: torch.zeros((n, 65536), device=f.device) for name in nets}
    key = look(f, c.cell)
    values = signs(c.y)
    for j in range(b):
        a = planes(raw[:, j])
        selected = by_key % b == j
        new = torch.cat(
            (key, look(a, c.cell), selected.view(1, k, 1).expand(n, -1, -1)), dim=-1
        )
        member = strata % b == j
        size = int(member.sum(1).max())
        pos = member.float().topk(size, dim=1).indices
        for sl in seq(size, max(256, 800000 // (n * k))):
            q = pos[:, sl]
            row = torch.cat([look(f, q), look(a, q), torch.ones_like(q[..., None])], dim=-1)
            other = by_key[None, None, :] != strata.gather(1, q)[:, :, None]
            dv = distances(q, c.cell)
            for name, net in nets.items():
                active = c.valid if name == "return" else c.valid & (~selected)
                w = net.weights(row, new, dv, active) * other[..., None]
                out = net.final(row, pool(w, values))
                result[name].scatter_add_(1, q, out * member.gather(1, q))
    return {name: z.view(n, 256, 256) for name, z in result.items()}


@torch.inference_mode()
def maps(model, decoder, features, heads, point, rgb, z, sites, replies, groups, full=True):
    n = len(rgb)
    device = features[0].device
    c = prediction.pack(sites, replies, device)
    strata = torch.as_tensor(np.asarray(groups).astype("int64"), device=device).flatten(1)
    # Unoccupied cells have no native pixels and never contribute to a score.
    strata = strata % K
    assert c.valid.all() and c.cell.shape == (n, K)
    k = torch.arange(K, device=device)
    assert (strata.gather(1, c.cell) == k).all()
    f = prediction.prepare_features(rgb, z, device)
    first = torch.as_tensor(z.astype("float32").mean(1), device=device)
    base = fixed_count.predict(point, f, sites, replies, groups)["stratum"]
    args = (model, decoder, features, first, c.cell, c.y)
    field = context(*args, B)
    out = correct(dict(heads, drop=heads["return"]), field, f, c, strata)
    out["eight"] = gather(field, strata % B)
    if full:
        out["single"] = gather(context(*args, K), strata)
        out["all"] = context(*args, 0)[:, 0]
    items = {"head": base}
    items.update({name: quantize(v.cpu().numpy()) for name, v in out.items()})
    return items
