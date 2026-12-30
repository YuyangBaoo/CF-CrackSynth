"""Photograph-level measurements from immutable logits, independent of any fitting code.
Native-area histograms account for all reference pixels, including extremely thin annotations.
"""

import json, math, hashlib, os, sys, time
from pathlib import Path
from functools import lru_cache
from scipy.special import expit
import numpy as np
import area_rank as ar
import native_scores as ns


def fingerprint(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def arrayhash(x):
    h = hashlib.sha256()
    for j in range(0, len(x), 32):
        h.update(np.ascontiguousarray(x[j : j + 32]).view(np.uint8))
    return h.hexdigest()


def scalar(p):
    return p.item() if isinstance(p, np.generic) else p


def ratio(a, b):
    return float(a / b) if b > 0 else None


@lru_cache(maxsize=64)
def area(height, width):
    a = ns.area(height, width)
    if a.max() > 65535:
        raise ValueError("unsupported cell size")
    return a.astype("u2")


def totals(hw, void=None):
    result = np.empty((len(hw), 256, 256), np.uint16)
    for j, (h, w) in enumerate(hw):
        result[j] = area(int(h), int(w))
        if void is not None:
            assert np.all(void[j] <= result[j])
            result[j] -= void[j]
    return result


def measure(raw, pos, tot, report, threshold):
    n = len(raw)
    assert 0 < threshold < 1
    nominal = np.float64(math.log(threshold / (1 - threshold)))
    stop = report["cuts"]["0.01"]
    tau = stop["logit"]
    info = {}

    def record(name, v):
        info.setdefault(name, []).append(v)

    for j in range(0, n, 32):
        q = raw[j : j + 32]
        u = pos[j : j + 32]
        t = tot[j : j + 32]
        # The queue is chosen on uniform image-grid probabilities, before consulting any local label.
        best, index, label, random = ns.inspection(expit(q), u)
        record("grid_score", best)
        record("grid_pos", label)
        record("grid_id", index)
        record("random", random)
        count = lambda m: m.sum((1, 2), dtype=np.int64)
        record("pos", count(u))
        record("neg", count(t - u))
        for name, exact in [("whole", q > tau), ("tie", q == tau), ("src", q >= nominal)]:
            record(name + "_tp", count(u * exact))
            record(name + "_fp", count((t - u) * exact))
        record("src_cells", count((q >= nominal) & (t > 0)))
    rec = {k: np.concatenate(v) for k, v in info.items()}
    for a, b in [("pos", "P"), ("neg", "N")]:
        assert int(rec[a].sum()) == report[b]
    for a, b in [
        ("whole_tp", "tp"),
        ("whole_fp", "fp"),
        ("tie_tp", "tied_p"),
        ("tie_fp", "tied_n"),
    ]:
        assert int(rec[a].sum()) == stop[b]
    tp = rec["src_tp"]
    fp = rec["src_fp"]
    g = rec["pos"]
    neg = rec["neg"]
    a = int(tp.sum())
    b = int(fp.sum())
    t = int(g.sum())
    u = int(neg.sum())
    den = tp + fp + g
    defined = den > 0
    cr = den[g > 0]
    blank = g == 0
    report["operating"] = dict(
        threshold=threshold,
        tp=a,
        fp=b,
        fn=t - a,
        predicted=a + b,
        recall=ratio(a, t),
        precision=ratio(a, a + b),
        fpr=ratio(b, u),
        dice_micro=ratio(2 * a, a + b + t),
        dice_macro=float(np.mean((2.0 * tp[defined]) / den[defined])),
        dice_positive=float(np.mean(2.0 * tp[g > 0] / cr)),
        undefined=int((~defined).sum()),
        nonempty_reference=int((g > 0).sum()),
        empty_reference=int(blank.sum()),
        blank_alarms=int((blank & (fp > 0)).sum()),
        blank_at_least_eight_cells=int((blank & (rec["src_cells"] >= 8)).sum()),
        blank_fpr=ratio(int(fp[blank].sum()), int(neg[blank].sum())),
    )
    report["queue"] = {
        str(rate): ns.inspection_summary(rec["grid_score"], rec["grid_pos"], g, rec["random"], rate)
        for rate in (0.05, 0.1, 0.2)
        if rate * n >= 1
    }
    f = stop["alpha"]
    rec["roc_tp"] = rec["whole_tp"] + f * rec["tie_tp"]
    rec["roc_fp"] = rec["whole_fp"] + f * rec["tie_fp"]
    assert (
        abs(rec["roc_tp"].sum() / t - stop["r"]) < 1.0e-11
        and abs(rec["roc_fp"].sum() / u - 0.01) < 1.0e-11
    )
    return rec


def audit(raw, pos, tot, parents, draws, seed, threshold):
    out, boot = ar.evaluate(raw, pos, tot, parents=parents, draws=draws, seed=seed)
    rec = measure(raw, pos, tot, out, threshold)
    return out, boot, rec


def save_results(dest, report, boot, obs):
    dest = Path(dest)
    ar_file = dest.with_suffix(".npz")
    part = dest.with_suffix(".part")
    # A failed subprocess may leave an incomplete part. Never treat it as complete.
    with open(part, "wb") as f:
        np.savez_compressed(f, draws=boot, **obs)
    if dest.exists():
        raise FileExistsError(dest)
    os.replace(part, ar_file)
    report["rows_sha256"] = fingerprint(ar_file)
    with open(part, "w", encoding="utf-8") as f:
        json.dump(report, f, sort_keys=True, allow_nan=False, default=scalar)
    os.replace(part, dest)


def process(prediction, folder, output, meta, draws, seed):
    started = time.monotonic()
    dest = Path(output)
    folder = Path(folder)

    def read(name):
        return np.load(folder / (name + ".npy"), allow_pickle=False, mmap_mode="r")

    rgbdesc = json.loads((folder / "manifest.json").read_bytes())
    assert rgbdesc["collection"] == meta["collection"]
    raw = np.load(prediction, allow_pickle=False, mmap_mode="r")
    assert (
        raw.dtype == np.float32
        and raw.shape == (rgbdesc["n"], 256, 256)
        and meta["logits"] == arrayhash(raw)
    )
    pos = read("pos")
    skip = read("void") if (folder / "void.npy").is_file() else None
    tot = totals(read("hw"), skip)
    ids = rgbdesc["ids"]
    if ids != sorted(set(ids)):
        raise ValueError("canonical evaluation order required")
    parents = rgbdesc["groups"] if draws else None
    rec, boot, rows = audit(raw, pos, tot, parents, draws, seed, meta["cut"])
    # Crack vs alligator crack is explicitly separated in the bridge data.
    if skip is not None:
        tot += skip
        union = np.add(pos, skip, dtype=np.uint16)
        assert (union <= tot).all()
        other, _, _ = audit(raw, union, tot, rgbdesc["groups"], 0, seed, meta["cut"])
        rec["including_areal_cracks"] = other
    rec.update(
        seed_resample=seed,
        identity=fingerprint(folder / "manifest.json"),
        model=meta,
        wall=time.monotonic() - started,
    )
    save_results(dest, rec, boot, rows)
    return (
        dest.stem,
        round(rec["cuts"]["0.01"]["r"] * 100, 4),
        round(rec["ap"]["ap16"] * 100, 4),
        round(rec["wall"], 2),
    )
