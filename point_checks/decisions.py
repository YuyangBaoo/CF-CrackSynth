"""Calculate both kinds of change in a lot without seeing the unchecked labels.

Both the base and the revised map use zero as cutoff. The difference in flagged
area is observable from those maps. Subtract the estimated change in hits to
estimate the difference in background flags. Positive saved = fewer false calls.
Only for the comparison with the truth do we need the class-specific counts.
"""

import argparse
from pathlib import Path

import numpy as np

from .design import PRIMARY, SEEDS
from .evaluation import FIRST, label
from .files import read, verify
from .resampling import lotmean
from .summarize import write


def table(root, panel, seed, arm):
    folder = root / "survey" / panel
    tag = "decoder" if arm in ("late", "late_half", "dec_split") else "main"
    out = folder / "measures" / label(FIRST, seed, tag)
    with np.load(folder / "ids.npz") as f:
        lot, area = f["lot"], f["eligible"]
    file = out / (arm + ".npz")
    verify(file, read(out / "summary.json")[arm]["sha"])
    with np.load(file) as f:
        m = f["movement"].astype(np.int64)
        headers = f["audit_headers"].tolist()
        g = f["audit"][:, headers.index("gain_estimate")]
        miss = f["audit"][:, headers.index("miss_estimate")]
        true = f["gain"]
        hidden = f["miss"]
    # Sum over true classes before computing the observable number of flags.
    flags = m.sum(1)
    delta = flags[:, 2] - flags[:, 1]
    spare = g - delta
    saved = m[:, 1, 1] - m[:, 1, 2]
    np.testing.assert_array_equal(true, m[:, 0, 2] - m[:, 0, 1])
    np.testing.assert_array_equal(true - delta, saved)
    np.testing.assert_allclose(spare - saved, g - true, rtol=1e-12, atol=1e-8)
    a = np.bincount(lot, weights=area)
    n = np.bincount(lot)
    z = dict(
        delta=delta,
        gain=true,
        saved=saved,
        estimated_gain=g,
        estimated_saved=spare,
        missed=hidden,
        estimated_missed=miss,
    )
    raw = {k: np.bincount(lot, weights=w) for k, w in z.items()}
    scaled = {k: lotmean(lot, area, w) for k, w in z.items()}
    rows = []
    for j in range(len(a)):
        rows.append(
            dict(
                panel=panel,
                seed=seed,
                method=arm,
                lot=j,
                eligible=int(a[j]),
                images=n[j],
                **{k + "_pixels": v[j] for k, v in raw.items()},
                **{k: v[j] for k, v in scaled.items()},
            )
        )
    return rows


def summary(rows):
    x = {
        k: np.array([r[k] for r in rows])
        for k in (
            "gain",
            "saved",
            "estimated_gain",
            "estimated_saved",
            "missed",
            "estimated_missed",
        )
    }
    g, w, u, v = (x[k] for k in ("gain", "saved", "estimated_gain", "estimated_saved"))
    yes = (g > 0) & (w > 0)
    claim = (u > 0) & (v > 0)
    out = dict(
        lots=len(g),
        truth_both=int(yes.sum()),
        report_both=int(claim.sum()),
        both_found=int((yes & claim).sum()),
        both_wrong=int((claim & ~yes).sum()),
        gain_tie=int((g == 0).sum()),
        saved_tie=int((w == 0).sum()),
        estimated_gain_tie=int((u == 0).sum()),
        estimated_saved_tie=int((v == 0).sum()),
        truth_more_hits=int((g > 0).sum()),
        truth_fewer_fp=int((w > 0).sum()),
        hit_sign=int((np.sign(g) == np.sign(u)).sum()),
        fp_sign=int((np.sign(w) == np.sign(v)).sum()),
        signed_pair=int(((np.sign(g) == np.sign(u)) & (np.sign(w) == np.sign(v))).sum()),
        gain_mae=np.abs(u - g).mean(),
        saved_mae=np.abs(v - w).mean(),
        **{k: v.mean() for k, v in x.items()},
    )
    np.testing.assert_allclose(out["gain_mae"], out["saved_mae"], rtol=1e-13)
    return out


def main(root):
    rows = []
    stats = []
    for arm in ("shared", "half", "dec_split", "late", "late_half"):
        for s in SEEDS:
            allsets = []
            for k in PRIMARY:
                records = table(root, k, s, arm)
                stats.append(dict(panel=k, seed=s, method=arm, **summary(records)))
                allsets.extend(records)
            stats.append(dict(panel="pooled_lots", seed=s, method=arm, **summary(allsets)))
            rows.extend(allsets)
    write(root / "reports" / "joint_lots.csv", rows)
    write(root / "reports" / "joint_summary.csv", stats)
    print("Lot conditions verified", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    main(p.parse_args().root)
