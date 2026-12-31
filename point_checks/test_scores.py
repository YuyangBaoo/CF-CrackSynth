"""Independent small examples for ties, duplicate grid cells and work-lot allocation."""

import numpy as np

from .audit import quantize
from .design import resampling, worklots
from .proposal import Locations, cell_ids
from .scores import combine, counts, far, geometry, histogram, summary


def check():
    s = np.array([8, 7, 7, 7, 6, 6, 3, -4], dtype=np.int16)
    y = np.array([1, 1, 0, 1, 0, 1, 0, 1])
    hist = histogram(np.stack([y, 1 - y]), s)
    r = summary(hist)
    np.testing.assert_allclose(
        [r["r1"], r["p1"], r["ap"], r["dice"], r["fpr"]],
        [
            (1 + 0.03 * 2) / 5,
            (1 + 0.03 * 2) / (1 + 0.03 * 3),
            (1.0 + 2 * 0.75 + 4 / 6 + 5 / 8) / 5,
            8 / 12,
            1.0,
        ],
    )
    assert np.array_equal(
        quantize(np.array([-300, -0.00001, 0, 0.00001, 300])), [-32768, -1, 0, 0, 32767]
    )
    # Horizontal ties at exactly 1% of 100 negatives, then a vertical step.
    h = np.zeros_like(hist)
    h[0, :4] = [1, 2, 3, 4]
    h[1, :4] = [1, 0, 0, 99]
    np.testing.assert_allclose(summary(h)["r1"], 0.6)
    shape = (512, 512)
    pix = np.array([0, 1, 512, 513, 39211])
    cells = cell_ids(shape, pix)
    sites = Locations(shape, pix, cells, np.full(5, 0.1), np.arange(5) / 5.0)
    y = np.zeros(shape, bool)
    y[:, 1::2] = True
    t = counts(y, sites)
    assert (t[:, 0, 0] == 0).all() and list(t.sum((1, 2))) == [y.sum() - 3, y.sum() - 2]
    assert np.array_equal(
        far(t, cells, 0).sum(0) == 0, np.isin(np.arange(65536).reshape(256, 256), cells)
    )
    z = np.full((256, 256), -1, np.int16)
    z[40:106, 72:89] = 9
    ref = (z >= 0).ravel()[cell_ids(shape)]
    assert combine([geometry(ref, z, sites)]) == dict(cldice=1.0, bf1=1.0)
    outside = far(np.ones((256, 256), bool), sites.cell).ravel()[cell_ids(shape)]
    total, distant = geometry(ref, z, sites, distant=outside)
    assert combine([distant]) == dict(cldice=1.0, bf1=1.0)
    # Four grid cells from the checked cell are censored, five are eligible.
    t = np.full_like(z, -1)
    t[0, 4:6] = 1
    both = (t >= 0).ravel()[cell_ids(shape)]
    all_counts, away = geometry(both, t, sites, distant=outside)
    assert all_counts[5] == 8 and away[5] == 4
    assert (away <= all_counts).all()
    records = [dict(uid=str(i), group=str(i // 4)) for i in range(172)]
    g = worklots("afri", records)
    assert g == worklots("afri", records[::-1]) and len(set(g.values())) == 5
    assert all(g[str(i)] == g[str(i // 4 * 4)] for i in range(len(g)))
    b = resampling("afri", 5)
    assert b.shape == (5000, 5) and np.all(b.sum(1) == 5)
    print("Passed tied scores, sites, masked geometry and paired resampling")


if __name__ == "__main__":
    check()
