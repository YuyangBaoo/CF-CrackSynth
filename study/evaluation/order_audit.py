"""Retrospective fixed-marginal loss bounds on enrolled common TUT carrier photographs.
Each measurement reuses one actual training minibatch with its exact core masks.
"""

import time, json, sys, argparse, gc
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
import paired_changes as c, contexts as q
import anchors, arrangement as a, additions, material
from generalize import load_state


@torch.no_grad()
def costs(z1, z2, aa, bb):
    u = ~(aa | bb)
    left = z1.double()
    right = z2.double()
    ordered = a.match(left, right, u)
    reverse = a.match(left, right, u, reverse=True)

    def loss(y):
        return c.union_loss(left, y, aa, bb, "union", None)

    lo, mid, hi = (loss(y) for y in (ordered, right, reverse))
    x = left.sigmoid()
    y = right.sigmoid()
    log_collision = 0.5 * (
        torch.logaddexp(2 * F.logsigmoid(left), 2 * F.logsigmoid(-left))
        + torch.logaddexp(2 * F.logsigmoid(right), 2 * F.logsigmoid(-right))
    )
    log_agreement = torch.logaddexp(
        F.logsigmoid(left) + F.logsigmoid(right), F.logsigmoid(-left) + F.logsigmoid(-right)
    )
    energy = lambda v: (v * u).sum() / u.sum().clamp_min(1)
    confidence = additions.independent(left, right, aa, bb)
    return torch.stack(
        [
            lo,
            mid,
            hi,
            confidence,
            -energy(log_collision),
            energy(log_collision - log_agreement),
            energy(x * (1 - x) + y * (1 - y)),
            energy((x - y).square()),
            energy((x - y).abs()),
            u.sum().double(),
        ]
    )


def run(dest):
    anchors.setup(0)
    dest.mkdir(parents=True, exist_ok=True)
    names = (
        "minimum",
        "registered",
        "maximum",
        "confidence_control",
        "confidence_log",
        "log_cosine",
        "variance_sum",
        "squared_difference",
        "absolute_difference",
        "untouched",
    )
    support = q.support("tutproxy")
    for i, source in enumerate(q.D):
        ctx = q.PairContext(source, dest, "hybrid")
        ctx.bind("tutproxy", support)
        for seed in range(3):
            X, Y = ctx.pairs(seed, False)
            for arm in ["union", "direct", "union_shuffle", "union_self"]:
                key = f"{i}_{seed}_{arm}"
                folder = Path("mechanism" if arm == "union_self" else "common")
                rec = folder / "fit" / (key + ".json")
                file = dest / (key + ".json")
                r = json.loads(rec.read_bytes())
                assert r["production"] == ctx.h
                if file.exists():
                    assert json.loads(file.read_bytes())["record"] == q.sha(rec)
                    continue
                state = load_state(r, folder / "weights" if arm == "union_self" else Path("frozen"))
                net = ctx.net.cuda().eval()
                net.load_state_dict(state)
                start = time.perf_counter()
                assert len(X) == len(Y) == 800
                values = []
                with torch.inference_mode():
                    for j in range(0, len(X), 8):
                        x = (
                            X[j : j + 8]
                            .transpose(0, 1)
                            .reshape(-1, 3, 256, 256)
                            .contiguous()
                            .float()
                            / 255.0
                        )
                        z1, z2 = net(x).chunk(2)
                        aa, bb = Y[j : j + 8].unbind(1)
                        values.append(costs(z1, z2, aa, bb))
                vals = torch.stack(values).cpu().numpy()
                assert vals.shape == (100, len(names)) and np.isfinite(vals).all()
                assert np.all(vals[:, 0] <= vals[:, 1] + 1.0e-11) and np.all(
                    vals[:, 1] <= vals[:, 2] + 1.0e-11
                )
                assert vals[:, 5].min() >= -1.0e-11
                dt = time.perf_counter() - start
                q.writeonce(
                    file,
                    dict(
                        id=key,
                        record=q.sha(rec),
                        state=r["state"],
                        columns=list(names),
                        rows=vals.tolist(),
                        batches=len(values),
                    ),
                )
                print(key, np.round(vals[:, :4].mean(0), 5), round(dt, 2), flush=True)
                del state
        del ctx
        gc.collect()
        torch.cuda.empty_cache()
    print("complete")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
