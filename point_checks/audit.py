"""Design-based estimates for a realized map. No dense outcomes enter a report.

The quantity of interest is a total over native pixels that were not inspected.
It changes with the sample. Figures per 10,000 use the fixed eligible area as
denominator, including inspected sites. Use independent Bernoulli inspections.
"""

import numpy as np

GAIN = "gain"
MISS = "miss"


def quantize(logits):
    """Monotone storage in steps of 1/512. The zero cutoff is preserved exactly."""
    logits = np.asarray(logits)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite score")
    return np.clip(np.floor(512.0 * logits), -32768, 32767).astype(np.int16)


def probability(code):
    return 1.0 / (1.0 + np.exp(-(np.asarray(code, dtype=np.float64) + 0.5) / 512.0))


def coefficient(code, base, kind):
    if kind == MISS:
        return (code < 0).astype(np.float64)
    if kind == GAIN:
        return (code >= 0).astype(np.float64) - (base >= 0)
    raise ValueError(kind)


def moments(pi, r, pair=None):
    """Estimated total correction, diagonal and ordered interaction contribution.

    pair[i,j] is the residual at check i when checks i and j are both removed.
    The last two entries estimate the expected squared error when added together.
    Either the interaction or the resulting estimate can be signed.
    """
    pi = np.asarray(pi, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    if pi.shape != r.shape or r.ndim != 1:
        raise ValueError("Expected two site vectors")
    if not (np.all((pi > 0.0) & (pi < 1.0)) and np.isfinite(r).all()):
        raise ValueError("Invalid observations")
    w = (1.0 - pi) / pi
    adjustment = w @ r
    diagonal = (w / pi) @ np.square(r)
    off = 0.0
    if pair is not None:
        pair = np.asarray(pair, dtype=np.float64)
        if pair.shape != (len(pi), len(pi)) or not np.isfinite(pair).all():
            raise ValueError("Invalid double deletion")
        contribution = w[:, None] * (r[:, None] - pair)
        np.fill_diagonal(contribution, 0.0)
        off = np.einsum("ij,ji->", contribution, contribution)
    return np.array([adjustment, diagonal, off], dtype=np.float64)


def held_area(eligible, cell):
    count = np.array(eligible, dtype=np.int64, copy=True)
    np.subtract.at(count.ravel(), cell, 1)
    if (count < 0).any():
        raise ValueError("More checks than eligible native pixels")
    return count


def report(hidden, base, code, locations, labels, one, both=None, *, fraction=0.0, cross=None):
    """Inputs are quantized logits. Only labels at sampled pixels are accepted.

    For splitting, one uses all and only the support fraction of the original draw
    for mapping. All other checks become audit items and the rest remain hidden.
    """
    y = np.asarray(labels, dtype=np.float64)
    pi = locations.pi
    idx = locations.cell
    if not (len(pi) == len(y) == len(one) == len(idx)):
        raise ValueError("Unexpected number of replies")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary replies")
    if not 0 <= fraction < 1:
        raise ValueError(fraction)
    if fraction:
        if both is not None:
            raise ValueError("Split audits do not use interactions")
        select = locations.split >= fraction
        pi = pi[select] * (1.0 - fraction) / (1.0 - fraction * pi[select])
        idx = idx[select]
        y = y[select]
        one = one[select]
    elif both is None:
        raise ValueError("Double deletions are required for a shared audit")
    before = base.ravel()[idx]
    model_count = probability(code) * hidden
    read = probability(one)
    seen = code.ravel()[idx]
    out = {}
    for name in (MISS, GAIN):
        A = coefficient(code, base, name)
        plugin = np.sum(A * model_count, dtype=np.float64)
        g = coefficient(one, before, name)
        r = g * (y - read)
        dr = dg = None
        if both is not None:
            dg = coefficient(both, before[:, None], name)
            dr = dg * (y[:, None] - probability(both))
        adj, diag, off = moments(pi, r, dr)
        raw, raw_diag, raw_off = moments(pi, g * y, None if dg is None else dg * y[:, None])
        vals = {
            "estimate": plugin + adj,
            "plugin": plugin,
            "diag": diag,
            "interaction": off,
            "direct": raw,
            "direct_diag": raw_diag,
            "direct_interaction": raw_off,
        }
        if not fraction:
            # Diagnostics for reuse of labels and finite-fold cross-fitting.
            for key, z in [("reuse", seen), ("fold", cross)]:
                if z is not None:
                    v = coefficient(z, before, name) * (y - probability(z))
                    vals[key] = plugin + moments(pi, v)[0]
        for key, v in vals.items():
            out[name + "_" + key] = float(v)
    return out
