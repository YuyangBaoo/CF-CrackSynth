"""Exact native-area recall and false-alarm matching for a one-image segmentor.
A coarse table locates candidate boundary bins. Every final cut is refined on raw
float32 logits, including every cluster bootstrap draw. No histogram interpolation
is used for recall. AP16 is separately identified, with deterministic raw-AP bounds.
"""

from __future__ import annotations
import numpy as np
import native_scores as ns

B = 65536


def bin_key(raw):
    if raw.dtype != np.float32 or not np.isfinite(raw).all():
        raise ValueError("finite float32 logits required")
    # Monotone bins of width 1/512 with clamped tails. Ties in the coarse index do not limit the ROC resolution.
    keys = np.floor(np.clip(raw, -64, 64) * np.float32(512)).astype(np.int32)
    return (keys + 32768).clip(0, B - 1).astype(np.uint16)


def ap_range(h):
    neg, pos = np.cumsum(h[:, ::-1], axis=1, dtype=np.int64)
    p0 = pos - h[1, ::-1]
    n0 = neg - h[0, ::-1]
    w = h[1, ::-1] / pos[-1]
    lo = np.divide(p0, p0 + neg, out=np.ones(B, float), where=(p0 + neg) > 0)
    hi = pos / np.maximum(pos + n0, 1)
    val = pos / np.maximum(pos + neg, 1)
    return dict(lower=float(w @ lo), upper=float(w @ hi), ap16=float(w @ val))


def groups(ids):
    keys = sorted(set(ids))
    lookup = {k: i for i, k in enumerate(keys)}
    return np.array([lookup[k] for k in ids], np.int32), len(keys)


def grouped_hist(raw, pos, tot, col, g):
    if raw.shape != pos.shape or raw.shape != tot.shape or raw.ndim != 3 or len(raw) != len(col):
        raise ValueError("same image grids")
    if pos.dtype.kind not in "iu" or tot.dtype.kind not in "iu":
        raise ValueError("integer native area")
    table = np.zeros((g, 2, B), np.uint32)
    count = np.zeros(g, np.int64)
    for a in range(0, len(col), 32):
        z = bin_key(raw[a : a + 32])
        for j, x in enumerate(z, a):
            k = col[j]
            count[k] += np.sum(tot[j], dtype=np.int64)
            if count[k] >= 2**32:
                raise ValueError("aggregate per cluster too large")
            h = ns.hist(x, pos[j], tot[j])
            table[k] += h.astype(np.uint32)
    return table


def weights(n, draws, seed):
    if not draws:
        return np.ones((1, n), np.int32)
    if n < 2:
        raise ValueError("at least two clusters")
    rng = np.random.default_rng(seed)
    return np.vstack(
        (
            np.ones((1, n), np.int32),
            rng.multinomial(n, np.full(n, 1 / n), size=draws).astype(np.int32),
        )
    )


def coarse(table, w, budgets):
    counts = np.ascontiguousarray(
        np.cumsum(table[:, :, ::-1].transpose(1, 2, 0), axis=1, dtype=np.uint32)
    )
    N = w @ counts[0, -1].astype(np.int64)
    P = w @ counts[1, -1].astype(np.int64)
    if min(N[0], P[0]) <= 0:
        raise ValueError("one class absent")
    ok = (N > 0) & (P > 0)

    def crossing(idx, frac):
        mat = w[idx]
        target = N[idx] * frac
        lo = np.zeros(len(mat), np.int64)
        hi = np.full(len(mat), B - 1, np.int64)

        def get(ch, at):
            return np.einsum("ij,ij->i", mat, counts[ch, at], dtype=np.int64, optimize=False)

        for _ in range(16):
            mi = (lo + hi) // 2
            over = get(0, mi) > target
            hi = np.where(over, mi, hi)
            lo = np.where(over, lo, mi + 1)
        assert np.array_equal(lo, hi)
        prev = np.maximum(lo - 1, 0)
        fp = get(0, prev) * (lo > 0)
        tp = get(1, prev) * (lo > 0)
        assert (fp <= target).all() and (get(0, lo) > target).all()
        return dict(rows=idx, code=B - 1 - lo, budget=target, fp=fp, tp=tp)

    result = {}
    for b in budgets:
        inds = np.flatnonzero(ok) if b == 0.01 else np.array([0], np.int64)
        result[b] = crossing(inds, b)
    return result, P, N


def gather(raw, pos, tot, col, wanted):
    # Binary search delimiters on raw score order, avoiding a dense pixel-by-draw table.
    lookup = np.zeros(B, bool)
    lookup[wanted] = True
    pack = []
    stride = raw.shape[1] * raw.shape[2]
    for j in range(0, len(raw), 64):
        v = raw[j : j + 64].reshape(-1)
        code = bin_key(v)
        use = np.flatnonzero(lookup[code] & (tot[j : j + 64].reshape(-1) > 0))
        if not len(use):
            continue
        group = col[j + use // stride]
        hit = pos[j : j + 64].reshape(-1)[use]
        neg = tot[j : j + 64].reshape(-1)[use] - hit
        pack.append((code[use], v[use], group, hit, neg))
    if not pack:
        raise AssertionError("no samples at boundary")
    key, score, group, hit, neg = [np.concatenate(v) for v in zip(*pack)]
    order = np.argsort(-score, kind="stable")
    key, score, group, hit, neg = (t[order] for t in (key, score, group, hit, neg))
    assert (key[1:] <= key[:-1]).all()
    starts = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1, len(key)]
    return {
        int(key[a]): (score[a:b], group[a:b], hit[a:b], neg[a:b])
        for a, b in zip(starts, starts[1:])
    }


def refine(a, pack, w, P, N):
    out = np.full(len(w), np.nan)
    point = None
    for code in np.unique(a["code"]):
        scores, grp, fg, bg = pack[int(code)]
        ordinal = np.flatnonzero(a["code"] == code)
        chg = np.flatnonzero(scores[:-1] != scores[1:]) + 1
        before = np.r_[0, chg]
        after = np.r_[chg, len(scores)]
        # The special constant case avoids expanding a fully tied grid in the bootstrap.
        if len(before) == 1:
            z = np.zeros((len(w[0]), 2), dtype=np.int64)
            np.add.at(z[:, 0], grp, fg)
            np.add.at(z[:, 1], grp, bg)
            grp = np.arange(len(z))
            fg, bg = z.T
            after[0] = len(z)
        rowsz = max(1, 2400000 // len(bg))
        for k in range(0, len(ordinal), rowsz):
            index = ordinal[k : k + rowsz]
            i = a["rows"][index]
            limit = a["budget"][index] - a["fp"][index]
            mult = w[i][:, grp].astype(np.int64)
            ix = np.arange(len(i))

            def accum(y):
                return np.c_[
                    np.zeros(len(ix), np.int64), np.cumsum(mult * y, axis=1, dtype=np.int64)
                ]

            cn = accum(bg)
            over = cn[:, after] > limit[:, None]
            if not over.any(axis=1).all():
                raise ArithmeticError("invalid boundary search")
            j = over.argmax(1)
            f0 = cn[ix, before[j]]
            f1 = cn[ix, after[j]]
            del cn
            cp = accum(fg)
            p0 = cp[ix, before[j]]
            p1 = cp[ix, after[j]]
            assert ((f0 <= limit) & (f1 > limit)).all()
            frac = (limit - f0) / (f1 - f0)
            hits = a["tp"][index] + p0 + frac * (p1 - p0)
            out[i] = hits / P[i]
            if i[0] == 0:
                threshold = float(scores[before[j[0]]])
                tp = int(a["tp"][0] + p0[0])
                fp = int(a["fp"][0] + f0[0])
                point = dict(
                    logit=threshold,
                    alpha=float(frac[0]),
                    r=float(out[0]),
                    prec=float(hits[0] / (hits[0] + a["budget"][0])),
                    whole_r=tp / int(P[0]),
                    whole_fpr=fp / int(N[0]),
                    tp=tp,
                    fp=fp,
                    tied_p=int(p1[0] - p0[0]),
                    tied_n=int(f1[0] - f0[0]),
                )
    if point is None:
        raise AssertionError("missing original")
    return point, out


def evaluate(raw, pos, tot, parents=None, draws=0, seed=918721, budgets=(0.005, 0.01, 0.02)):
    if 0.01 not in budgets or not all(0 < u < 1 for u in budgets):
        raise ValueError("budgets")
    if parents is None:
        parents = ["single"] * len(raw)
    col, n = groups(parents)
    table = grouped_hist(raw, pos, tot, col, n)
    h = table.sum(0, dtype=np.int64)
    w = weights(n, draws, seed)
    sets, P, N = coarse(table, w, budgets)
    del table
    touched = np.unique(np.concatenate([a["code"] for a in sets.values()]))
    pack = gather(raw, pos, tot, col, touched)
    report = dict(
        P=int(P[0]),
        N=int(N[0]),
        ap=ap_range(h),
        cuts={},
        groups=n,
        draws=draws,
        usable=int(((P[1:] > 0) & (N[1:] > 0)).sum()),
    )
    for b, data in sets.items():
        info, vals = refine(data, pack, w, P, N)
        if b == 0.01:
            resamples = vals
        report["cuts"][str(b)] = info
    return report, resamples
