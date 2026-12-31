"""Convert sealed maps to tied-score histograms and within-photo changes.

Outputs have no RGB values or label locations. Columns of transition counts
are negative for both maps, base only, updated only and positive for both.
The two rows denote actual crack and actual background, respectively.
"""

import numpy as np

from .resampling import certificate, indices
from .scores import NBIN, histogram, summary


def transition(truth, code, base):
    assert code.shape == base.shape and truth.shape == (2, *code.shape)
    key = (code >= 0).astype(np.uint8) * 2 + (base >= 0)
    return np.stack(
        [np.bincount(key.ravel(), weights=a.ravel(), minlength=4) for a in truth]
    ).astype(np.int64)


def transitions(truth, code, base):
    assert len(truth) == len(base) == len(code) and len(base) <= 256
    key = (code >= 0).astype(np.uint16) * 2 + (base >= 0)
    key += 4 * np.arange(len(key), dtype=np.uint16)[:, None, None]
    return np.stack(
        [
            np.bincount(key.ravel(), weights=a.ravel(), minlength=len(code) * 4).reshape(-1, 4)
            for a in truth.transpose(1, 0, 2, 3)
        ],
        axis=1,
    ).astype(np.int64)


def batchhist(truth, code):
    assert truth.shape == (len(code), 2, 256, 256)
    return histogram(truth.transpose(1, 0, 2, 3), code)


def stats(x):
    n = x.sum((1, 2))
    pos = x[:, 0].sum(1)
    blank = (pos == 0) & (n > 0)
    recovered = x[:, 0, 2]
    lost = x[:, 0, 1]
    added = x[:, 1, 2]
    cleared = x[:, 1, 1]
    return dict(
        images=len(x),
        positive_images=int((pos > 0).sum()),
        blank=int(blank.sum()),
        blank_fp=int(x[blank, 1, 2:].sum()),
        blank_n=int(n[blank].sum()),
        blank_flagged=int((x[blank, 1, 2:].sum(1) > 0).sum()),
        regained=int(recovered.sum()),
        lost=int(lost.sum()),
        new_fp=int(added.sum()),
        removed_fp=int(cleared.sum()),
        more_hits=int((recovered > lost).sum()),
        fewer_hits=int((recovered < lost).sum()),
        more_hits_no_more_fp=int(((recovered > lost) & (added <= cleared)).sum()),
        fewer_hits_no_fewer_fp=int(((recovered < lost) & (added >= cleared)).sum()),
    )


class Tally:
    def __init__(self, rows, lot=None, consecutive=None, far=False, screen=False):
        self.n = len(rows)
        self.h = np.zeros((2, NBIN), dtype=np.int64)
        self.test = np.array([r["split"] == "test" for r in rows], bool)
        self.ht = np.zeros_like(self.h) if self.test.any() else None
        self.hf = np.zeros_like(self.h) if far else None
        self.ids = {}
        self.lots = {}
        for key, ix in [("lot", lot), ("ordered", consecutive)]:
            if ix is None:
                continue
            ids = np.asarray(ix, dtype=np.int64)
            assert len(ids) == self.n and ids.min() == 0
            self.ids[key] = ids
            self.lots[key] = np.zeros((int(ids.max() + 1), 2, NBIN), dtype=np.uint32)
        self.screen = screen
        self.cells = np.zeros((self.n, 2, 4), dtype=np.int64)
        if screen:
            self.inside = np.zeros_like(self.cells)
        self.i = 0

    def add(self, start, t, z, base, buffered=None, eligible=None):
        end = start + len(z)
        assert start == self.i and len(t) == len(z)
        self.i = end
        self.cells[start:end] = transitions(t, z, base)
        if self.screen:
            self.inside[start:end] = transitions(t * eligible[:, None], z, base)
        if self.hf is not None:
            self.hf += batchhist(buffered, z)
        if self.lots:
            for i, (a, b) in enumerate(zip(t, z, strict=True), start=start):
                h = histogram(a, b)
                self.h += h
                if self.test[i]:
                    self.ht += h
                src = h.astype(np.uint32)
                for key, mat in self.lots.items():
                    mat[self.ids[key][i]] += src
        else:
            self.h += batchhist(t, z)
            mask = self.test[start:end]
            if mask.any():
                self.ht += batchhist(t[mask], z[mask])

    def finish(self, panel):
        assert self.i == self.n
        assert self.h.max() < 2**32 and self.cells.max() < 2**32
        s = summary(self.h)
        assert s["tp"] == self.cells[:, 0, 2:].sum() and s["fp"] == self.cells[:, 1, 2:].sum()
        assert s["pos"] == self.cells[:, 0].sum() and s["neg"] == self.cells[:, 1].sum()
        results = {"all": s, "changes": stats(self.cells)}
        out = {"hist": self.h.astype("<u4"), "movement": self.cells.astype("<u4")}
        if self.ht is not None:
            results["test"] = summary(self.ht)
            out["test_hist"] = self.ht.astype("<u4")
        if self.hf is not None:
            results["far"] = summary(self.hf)
            out["far_hist"] = self.hf.astype("<u4")
        if self.screen:
            out["accepted"] = self.inside.astype("<u4")
            results["accepted"] = stats(self.inside)
        for key, vals in self.lots.items():
            assert np.array_equal(vals.sum(0), self.h)
            boot, table = certificate(vals, indices(panel, len(vals)))
            assert abs(float(boot[0]) - s["r1"]) < 1.0e-12
            out.update({key + "_" + name: v for name, v in table.items()})
            out[key + "_r1"] = boot
        return results, out
