"""One common decoder context, two maps, and a paired counterfactual audit.

No access to unqueried labels. Inputs are RGB, image-only priors and replies.
A selection is removed by index, including its position. Other selected
native pixels in the same output cell remain in the input.
"""
from types import SimpleNamespace

import numpy as np
import torch

from point_checks import context_fit, decoder_maps, detectors, fit, prediction
from point_checks import route_maps as rm, sam_train
from point_checks.audit import quantize
from point_checks.context_bank import planes
from point_checks.files import seq
from point_checks.network import look, distances, signs, pool
from point_checks.withdrawal import remove


def load(root, seeds):
    fit.setup(0)
    enc = detectors.sam(root / "reference" / "sam2.1_hiera_small.pt")
    base = enc.model.sam_mask_decoder
    return enc, {
        s: (
            sam_train.load_state(base, root / "sam_tuned", s),
            context_fit.restore(root / "routed", "return", s),
        ) for s in seeds
    }


def update(net, f, mask, readings, query=None):
    """Reuse the fitted return head. Every query sees the same complete map."""
    n, k = readings.cell.shape
    a = planes(mask)
    key = torch.cat((look(f, readings.cell), look(a, readings.cell),
                     torch.zeros_like(readings.y[..., None])), dim=-1)
    if query is None:
        idx = torch.arange(65536, device=f.device).expand(n, -1)
    else:
        idx = query
    ans = []
    for sl in seq(idx.shape[1], max(64, 800000 // (n * k))):
        q = idx[:, sl]
        row = torch.cat((look(f, q), look(a, q), torch.ones_like(q[..., None])), dim=-1)
        w = net.weights(row, key, distances(q, readings.cell), readings.valid)
        ans.append(net.final(row, pool(w, signs(readings.y))))
    z = torch.cat(ans, 1)
    return z.reshape(n, 256, 256) if query is None else z


def stored(a):
    return quantize(a.cpu().numpy())


def withdrawals(model, dec, net, features, prof, prior, cell, labels, requests):
    """One batch of requests on one photograph, returning just two scores per deletion."""
    k = len(requests)
    ci, yi = remove(cell, requests), remove(labels, requests)
    prior = prior.expand(k, -1, -1)
    prompt = sam_train.inputs(model, prior, ci, yi, image_only=(ci.shape[1] == 0))
    mask = sam_train.decode(dec, [a.expand(k, -1, -1, -1) for a in features], prompt)
    if not ci.shape[1]:
        ci = torch.full((k, 1), -1, device=cell.device)
        yi = torch.zeros_like(ci, dtype=labels.dtype)
    reads = prediction.Readings(ci, yi, torch.zeros_like(yi))
    q = cell[requests, None]
    base = mask.flatten(1).gather(1, q)
    z = update(net, prof.expand(k, -1, -1, -1), mask, reads, q)
    return stored(torch.cat((base, z), 1))


@torch.inference_mode()
def pair(models, rgb, priors, sites, values, exhaustive=False, omit=True):
    """Encode once for all fits. Each fit shares one full prompt decode with its control."""
    enc, fitted = models
    feats = rm.embed(enc, rgb)
    f = prediction.prepare_features(rgb, priors, "cuda")
    c = prediction.pack(sites, values, "cuda")
    p = priors.astype("float32").mean(1)
    first = torch.as_tensor(p, device="cuda")
    results = {}
    for s, (dec, head) in fitted.items():
        if any(not len(l.cell) for l in sites):
            masks = []
            for i, l in enumerate(sites):
                a = sam_train.inputs(enc.model, first[i:i+1], c.cell[i:i+1,:len(l.cell)],
                                     c.y[i:i+1,:len(l.cell)], image_only=not len(l.cell))
                masks.append(sam_train.decode(dec, [v[i:i+1] for v in feats], a))
            raw = torch.cat(masks)
        else:
            raw = decoder_maps.Decoders.apply(
                SimpleNamespace(model=enc), dec, p, [l.cell for l in sites], values)
            raw = torch.as_tensor(raw, device="cuda")
        results[f"base{s}"] = stored(raw)
        results[f"map{s}"] = stored(update(head, f, raw, c))
        if not omit:
            continue
        out = []
        for i, y in enumerate(values):
            request = np.arange(len(y)) if exhaustive else np.flatnonzero(y)
            for sl in seq(len(request), 24):
                out.append(withdrawals(
                    enc.model, dec, head, [v[i:i+1] for v in feats], f[i:i+1],
                    first[i:i+1], c.cell[i,:len(y)], c.y[i,:len(y)],
                    torch.as_tensor(request[sl], device="cuda")))
        results[f"withdraw{s}"] = np.concatenate(out) if out else np.empty((0, 2), np.int16)
    return results
