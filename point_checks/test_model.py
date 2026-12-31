"""Direct evaluation after explicit key removal, including repeated grid cells."""

import argparse
from pathlib import Path

import numpy as np
import torch

from .audit import quantize
from .fit import restore, setup
from .network import Corrector, distances, look, signs
from .prediction import Readings, map_logits, prepare_features, survey
from .proposal import areas, choose, probability


@torch.inference_mode()
def direct(net, x, t, ix, valid):
    d = distances(ix, ix)
    one, two = net.deletions(x, t, d, valid)
    a = (one - two.diagonal(dim1=1, dim2=2)).abs()[valid].max().item()
    b = 0.0
    n = 0
    for r in range(len(x)):
        take = torch.where(valid[r])[0]
        if not len(take):
            continue
        start, end = torch.meshgrid(take, take, indexing="ij")
        i, j = start.flatten(), end.flatten()
        for both in [False, True]:
            if not both:
                i, j = take, take
            else:
                i, j = start.flatten(), end.flatten()
            for idx in range(0, len(i), 256):
                ii = i[idx : idx + 256]
                jj = j[idx : idx + 256]
                # Rebuild all supports from scratch. Replace both deleted keys by
                # unrelated sentinel inputs as a separate leakage diagnostic.
                k = x[r][None].expand(len(ii), -1, -1).clone()
                y = t[r][None].expand(len(ii), -1).clone()
                mask = valid[r][None].expand(len(ii), -1).clone()
                z = torch.arange(len(ii), device=x.device)
                mask[z, ii] = False
                mask[z, jj] = False
                y[~mask] = 1.0 - y[~mask]
                k[~mask] = 0.0
                ans = net.final(
                    x[r, ii, None], _sum(net, x[r, ii, None], k, d[r, ii, None], y, mask)
                )[:, 0]
                ref = two[r, ii, jj] if both else one[r, ii]
                e = (ref - ans).abs().max().item()
                if both:
                    b = max(b, e)
                else:
                    a = max(a, e)
                n += len(ii)
    assert a < 5.0e-5 and b < 5.0e-5, (a, b)
    return n, a, b


def _sum(net, q, k, d, t, mask):
    w = net.weights(q, k, d, mask)
    return torch.einsum("bqkh,bks->bqhs", w.double(), signs(t).double())


@torch.inference_mode()
def test(net, device):
    g = torch.Generator(device=device).manual_seed(71261)
    ix = torch.randint(65536, (4, 21), generator=g, device=device)
    ix[0, :] = -1
    ix[1, 1:] = -1
    ix[2, 7:] = -1
    ix[3, 1] = ix[3, 0]
    f = torch.randn(4, 20, 256, 256, device=device, generator=g)
    t = torch.randint(2, ix.shape, generator=g, device=device).float()
    read = Readings(ix, t, torch.rand(t.shape, device=device, generator=g))
    print("Explicitly masked", direct(net, look(f, ix), t, ix, read.valid))
    a = map_logits(net, f, read, queries=ix, precise=True)["shared"]
    b = net.measured(look(f, ix), t, distances(ix, ix), read.valid, copy=True, precise=True)[0]
    torch.testing.assert_close(a, b, atol=1.0e-5, rtol=1.0e-5)
    rng = np.random.default_rng(2406)
    raw = rng.normal(-3.0, 2.0, size=(2, 5, 256, 256)).astype("float32")
    rgb = rng.integers(256, size=(2, 256, 256, 3), dtype="uint8")
    f = prepare_features(rgb, raw, device)
    sites = []
    for j, shape in enumerate([(256, 256), (755, 639)]):
        q = probability(raw[j], areas(shape), 32)
        sites.append(choose(shape, q, f"test-{j}"))
    labels = [rng.integers(0, 2, size=len(l.pi)) for l in sites]
    maps, rows = survey(net, f, quantize(raw.mean(1)), sites, labels)
    assert len(rows) == 2 and maps["shared"].shape == (2, 256, 256)
    print("Full map and audit", [(r["checks"], r["hits"]) for r in rows])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    setup(0)
    m = (
        restore(args.model, device=args.device)
        if args.model
        else Corrector().eval().to(args.device)
    )
    test(m, args.device)
