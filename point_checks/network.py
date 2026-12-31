"""Correction of a fixed map with site-specific, additive point evidence.

Coordinates refer to a common image grid. Each item in the key list represents one
native pixel. Repeated cell indices are intentional when the source is larger.
No field label is used to determine affinity or to select query locations.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F

GRID = 256
VIEWS = (128, 192, 256, 384, 512)
RANGES = (2.0, 5.0, 11.0, 26.0, 65.0, 256.0)


def gauss(g, s):
    if s < 0.36:
        return g
    d = math.ceil(2.8 * s)
    v = torch.arange(-d, d + 1, device=g.device).float()
    a = torch.exp(-0.5 * (v / s) ** 2)
    a = a / a.sum()
    return F.conv2d(
        F.pad(
            F.conv2d(F.pad(g, (d, d, 0, 0), "reflect"), a.view(1, 1, 1, -1)),
            (0, 0, d, d),
            "reflect",
        ),
        a.view(1, 1, -1, 1),
    )


def basefeats(im, z):
    g = im.mean(1, True)
    b = gauss(g, 4.0)
    sig = gauss((g - b).abs(), 4.0)
    d = (b - g) / (0.02 + sig)
    v = (gauss(g, 1) - g) / (0.02 + sig)
    return torch.cat([z.clamp(-15, 15) * 0.25, d.clamp(-5, 5), v.clamp(-5, 5), g * 2 - 1], 1)


def base12(im, z):
    """im is float RGB [0,1], z contains five detector logits before clipping."""
    assert z.shape[1:] == (len(VIEWS), GRID, GRID)
    raw = basefeats(im, z)
    avg = z.sigmoid().mean(1, keepdim=True)
    return torch.cat(
        [
            raw,
            0.24 * z.mean(1, keepdim=True),
            avg,
            F.avg_pool2d(avg, 9, 1, 4),
            (0.5 * z).sigmoid().std(1, keepdim=True),
        ],
        1,
    )


def look(s, idx):
    return (
        s.flatten(2)
        .gather(2, idx.clamp_min(0)[:, None].expand(-1, s.size(1), -1))
        .transpose(1, 2)
    )


def features(im, z):
    """Detector profile, image contrast and nested square neighbourhoods."""
    f = base12(im, z)
    level = (f[:, 8:9] * (0.5 / 0.24)).sigmoid()
    high = [F.max_pool2d(level, 2 * r + 1, 1, r) for r in (1, 3, 7, 15)]
    low = [-F.max_pool2d(-level, 2 * r + 1, 1, r) for r in (1, 3, 7)]
    return torch.cat([f, level] + high + low, 1)


def distances(q, k):
    """Squared distance in map cells. Padding is subsequently masked."""
    q = q.clamp_min(0)
    k = k.clamp_min(0)
    dx = (q % GRID)[:, :, None] - (k % GRID)[:, None, :]
    dy = (q // GRID)[:, :, None] - (k // GRID)[:, None, :]
    return dx.float().square() + dy.float().square()


def signs(t):
    return torch.stack((t, 1.0 - t), -1)


def pool(weights, values, precise=False):
    """Apply the same affinities to each partition and outcome channel."""
    w = weights.transpose(2, 3).flatten(1, 2)
    if precise:
        w = w.double()
    pooled = torch.bmm(w, values.to(w.dtype))
    return pooled.unflatten(1, (weights.size(1), 6))


class Corrector(nn.Module):
    """A label-independent comparison network with a label-dependent readout.

    A single vertex corresponds to a checked native pixel. Only the index of
    that vertex is withdrawn. Two native pixels in one map cell can still inform
    one another. No normalization step uses a withheld outcome.
    """

    def __init__(self, mode="learned"):
        super().__init__()
        self.mode = mode
        self.compress = nn.Sequential(nn.Linear(20, 16), nn.SiLU(), nn.Linear(16, 4))
        self.fact = nn.Sequential(nn.Linear(13, 20), nn.SiLU(), nn.Linear(20, 6))
        self.post = nn.Sequential(
            nn.Linear(32, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def weights(self, q, k, d, valid):
        if self.mode == "image":
            return d[..., None].expand(-1, -1, -1, 6) * 0.0
        if self.mode in ("radial", "bilateral", "global"):
            log_w = -0.5 * d[..., None] / d.new_tensor(RANGES).square()
            if self.mode == "bilateral":
                log_w = log_w - 0.90 * (q[:, :, None, 8] - k[:, None, :, 8]).abs()[..., None]
            if self.mode == "global":
                log_w = log_w * 0.0
            return log_w.clamp_min(-24.0).exp() * valid[:, None, :, None]
        rho = 0.2 * (d + 0.5).log()
        u = self.compress(q)[:, :, None, :]
        v = self.compress(k)[:, None, :, :]
        delta = (u - v).abs()
        rel = torch.cat([rho[..., None], u.expand_as(delta), v.expand_as(delta), delta], -1)
        if self.mode == "distance":
            rel = rel.clone()
            rel[..., 1:] = 0.0
        elif self.mode == "appearance":
            rel = rel.clone()
            rel[..., 0] = 0.0
        elif self.mode != "learned":
            raise ValueError(self.mode)
        return self.fact(rel).clamp(-12.0, 4.0).exp() * valid[:, None, :, None]

    def final(self, q, s):
        evidence = (s.float().clamp_min(0.0) + 0.15).log().flatten(-2)
        shift = self.post(torch.cat([q, evidence], -1)).squeeze(-1)
        return q[..., :5].mean(-1) * 4.0 + shift

    def measured(self, x, t, d, valid, copy=False, precise=False):
        w = self.weights(x, x, d, valid)
        if not copy:
            block = torch.eye(t.size(1), dtype=torch.bool, device=x.device)
            w = w.masked_fill(block[None, :, :, None], 0.0)
        values = signs(t)
        sums = pool(w, values, precise)
        return self.final(x, sums), w, values, sums

    def deletions(self, x, t, d, valid, chunk_size=16):
        """Single and ordered double omissions without refitting the detector.

        Output [b,i,j] is the score at i conditional on all labels except i,j.
        The second operation subtracts the contribution of j to the score at i.
        """
        one, w, val, tot = self.measured(x, t, d, valid, precise=True)
        parts = []
        for start in range(0, t.size(1), chunk_size):
            sl = slice(start, start + chunk_size)
            terms = w[:, :, sl, :, None].double() * val[:, None, sl, None, :].double()
            x2 = x[:, :, None, :].expand(-1, -1, terms.size(2), -1)
            parts.append(self.final(x2, tot[:, :, None] - terms))
        return one, torch.cat(parts, -1) if parts else one.new_empty((len(x), 0, 0))

    def forward(self, q, k, d, t, valid):
        return self.final(q, pool(self.weights(q, k, d, valid), signs(t)))
