"""Label-free, conventional grayscale valley transforms and a development-only scale diagnostic."""

import sys, math, json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import material as m
import pilot


def smooth(x, r):
    if not r:
        return x
    d = math.ceil(3 * r)
    k = torch.arange(-d, d + 1, device=x.device, dtype=x.dtype)
    z = torch.exp(-k.square() / (2 * r * r))
    z = z / z.sum()
    h = F.conv2d(F.pad(x, (d, d, 0, 0), "reflect"), z[None, None, None, :])
    return F.conv2d(F.pad(h, (0, 0, d, d), "reflect"), z[None, None, :, None])


def profile(x, r):
    h, w = x.shape[-2:]
    base = F.pad(x, (r, r, r, r), "reflect")
    d = 0
    for i in range(4 if r < 3 else 8):
        angle = i * math.pi / (4 if r < 3 else 8)
        u, v = [int(round(r * q)) for q in (math.cos(angle), math.sin(angle))]
        a = base[:, :, r + u : r + u + h, r + v : r + v + w]
        b = base[:, :, r - u : r - u + h, r - v : r - v + w]
        diff = (torch.minimum(a, b) - x).relu()
        d = torch.maximum(d, diff) if i else diff
    return d


def signals(x):
    g = x.mean(1, True)
    a = torch.zeros_like(g)
    d = a.clone()
    v = a.clone()
    u = a.clone()
    gg = 0
    stack = []
    for i, r in enumerate([1, 2, 4, 8, 16, 32, 48]):
        bl = smooth(g, 0 if i == 0 else r / 4)
        k = profile(bl, r)
        q = (smooth(bl, r * 0.5) - bl).relu()
        u = torch.maximum(u, q)
        a = torch.maximum(a, k)
        d = torch.maximum(d, k / r**0.20)
        v = torch.maximum(v, k if r <= 4 else k / r**0.25)
        if r <= 4:
            thin = a
        if r == 16:
            middle = a
        if r >= 8:
            gg = torch.maximum(gg, k) if r > 8 else k
        stack.append(k)
    x1, x2, x3, x4, x5, x6, x7 = stack
    return dict(
        thin=thin,
        middle=middle,
        max=a,
        decay=d,
        band=v,
        wide=gg,
        valley=u,
        level=(0.7 * a + 0.3 * u),
        sum=sum(stack) / len(stack),
        mixed=(0.6 * a + 0.4 * sum(stack) / len(stack)),
    )


def run():
    for t in m.D:
        _, (x, y) = pilot.cache(t, "val", True)
        banks = {}
        for j in range(0, len(x), 24):
            z = signals(m.image_tensor(x[j : j + 24], "cuda"))
            for k, w in z.items():
                banks.setdefault(k, []).append(w[:, 0].cpu().numpy())
        vals = {}
        for k, z in banks.items():
            ch = np.concatenate(z)
            v = pilot.metrics((x, y), ch)
            vals[k] = {kk: v[kk] for kk in ("r1", "ap", "auc0", "auc1")}
        print(t, "R1", [(k, round(v["r1"] * 100, 2)) for k, v in vals.items()], flush=True)
        file = Path(sys.argv[1]) / (t + ".json")
        file.parent.mkdir(exist_ok=True)
        with file.open("x") as f:
            json.dump(vals, f, allow_nan=False)


if __name__ == "__main__":
    run()
