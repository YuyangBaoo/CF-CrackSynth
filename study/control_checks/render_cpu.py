"""CPU version of the registered pair renderer for a descriptive, frozen-weight audit.
The function below matches registration/paired_changes.py except device selection.
"""

import intervention as it
import material as m
import numpy as np
import torch
import torch.nn.functional as F


def shocks(xx, base, seed=0, n=800, keep=False, upper=2.7, with_support=False):
    """Generate exactly n pairs, holding one carrier fixed within every pair.
    The second view can also remain untreated in the one-trace control.
    """
    assert len(xx) == 64
    rng = np.random.default_rng(41106 + seed)
    bg = m.image_tensor(xx, "cpu")
    ids = it.epochs(len(xx), n, 70211 + seed)
    img = []
    label = []
    extent = []
    for b in range(0, n, 32):
        x = bg[ids[b : b + 32]].repeat(2, 1, 1, 1)
        l = len(x)
        d = base[rng.integers(len(base), size=l)]

        def dev(a):
            return torch.as_tensor(a, dtype=torch.float32, device="cpu")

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
