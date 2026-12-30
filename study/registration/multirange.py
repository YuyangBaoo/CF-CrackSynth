"""Development only. Use the same fixed, label-free image transform for all domains.
A dark-valley response is classical preprocessing and not the contribution of the paired experiment.
"""

import numpy as np
import torch, torch.nn.functional as F
import width_scan as w
import material as m, paired_changes as c


def representations(x, keys):
    g = x.mean(1, True)
    if "rgb" in keys:
        yield "rgb", x
    if "top" in keys:
        yield "top", c.rep(x, "top")
    if not (set(keys) - {"rgb", "top"}):
        return
    d = w.signals(x)
    reduced = F.avg_pool2d(g, 15, 1, padding=7, count_include_pad=False) - g
    med = w.smooth(g, 16) - g
    allranges = d["sum"]
    features = dict(
        summ=3 * allranges,
        centered=2.5 * allranges + 0.55 * med,
        light=3 * allranges + 0.4 * (0.55 - g),
        wide=1.4 * d["max"],
        valleys=1.4 * (allranges + reduced.relu() + 0.3 * med.relu()),
        dark=1.2 * (0.6 - g),
        hybrid=1.85 * allranges + 0.40 * d["thin"] + 0.35 * med.relu(),
        broad=1.6 * d["wide"] + 0.35 * reduced.relu(),
    )
    for a in keys:
        if a in features:
            yield a, (0.60 - features[a]).clamp(0, 1).expand(-1, 3, -1, -1)


@torch.no_grad()
def bank(arr, keys):
    out = {k: [] for k in keys}
    for j in range(0, len(arr), 32):
        x = m.image_tensor(arr[j : j + 32], "cuda")
        for k, v in representations(x, keys):
            out[k].append(v.mul(255).round().byte().permute(0, 2, 3, 1).contiguous().cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}
