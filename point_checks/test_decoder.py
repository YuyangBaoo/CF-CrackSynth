"""Smoke-test the decoder on development material and check the prompt convention."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import detectors
from .audit import held_area, quantize
from .fit import setup
from .proposal import probability
from .sam_train import decode, inputs, load_state
from .scores import histogram, summary
from .simulation import CODES, sampled


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("bank", "checkpoint", "trained"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    setup(0)
    model = detectors.sam(a.checkpoint)
    base = model.model.sam_mask_decoder
    trained = load_state(base, a.trained, 0)
    results = []
    for key in CODES:
        with np.load(a.bank / (key + ".npz")) as b:
            rgb, y, n, z = [b[k] for k in ("x", "pos", "tot", "z")]
        rng = np.random.default_rng(105617 + ord(key) * 53)
        loc, t, pos = zip(
            *[sampled(g, v, probability(l, v, 128), rng) for g, v, l in zip(y, n, z)]
        )
        tally = [np.stack([v, held_area(m, u.cell) - v]) for v, m, u in zip(pos, n, loc)]
        scores = []
        prior = z.astype(np.float32).mean(1)
        for net in (base, trained):
            model.model.sam_mask_decoder = net
            codes = []
            for j in range(0, len(y), 4):
                v = slice(j, j + 4)
                prompts = [u.cell for u in loc[v]]
                raw = detectors.prompts(model, rgb[v], prompts, t[v], prior[v], ("guided",))[
                    "guided"
                ]
                if j == 0:
                    cache = model._features
                    f = [x[:1] for x in [cache["image_embed"], *cache["high_res_feats"]]]
                    data = [
                        torch.as_tensor(item, device="cuda")
                        for item in (prior[:1], prompts[0][None], t[0][None])
                    ]
                    actual = decode(net, f, inputs(model.model, *data))[0].cpu().numpy()
                    np.testing.assert_allclose(actual, raw[0], rtol=1e-5, atol=2e-5)
                codes.append(quantize(raw))
            bins = sum(histogram(a, b) for a, b in zip(tally, np.concatenate(codes)))
            r = summary(bins)
            scores.append([r[k] for k in ("r1", "ap", "dice")])
        results.append(scores)
        print(key, np.round(100 * np.array(scores), 2), flush=True)
    print("equal", np.round(100 * np.mean(results, axis=0), 2))


if __name__ == "__main__":
    main()
