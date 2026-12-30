"""Native-area tests and fixed-workload checks with known generated arrays.
Optional stress sizes exercise the actual archive-independent scoring code.
"""

from pathlib import Path
import tempfile, json, time, sys
import numpy as np
from scipy.special import expit
import field_stats as stats
import native_scores as n


def stress(how, draws):
    rng = np.random.default_rng(420)
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d)
        hw = np.array(
            [(224, 224)] * how
            if not draws
            else [(int(rng.integers(720, 3512)), int(rng.integers(720, 4154))) for _ in range(how)],
            dtype=np.int32,
        )
        tot = stats.totals(hw)
        for fname in ["raw", "pos"]:
            a = np.lib.format.open_memmap(
                p / (fname + ".npy"),
                mode="w+",
                dtype=np.float32 if fname == "raw" else np.uint16,
                shape=(how, 256, 256),
            )
            for i in range(0, how, 32):
                x = tot[i : i + 32]
                z = rng.normal(-3.0, 4, x.shape).astype(np.float32)
                if fname == "raw":
                    a[i : i + len(x)] = z
                else:
                    rows = x * (z > 6)
                    rows[::3] = 0
                    a[i : i + len(x)] = rows
            a.flush()
            del a
        del tot
        z = np.load(p / "raw.npy", mmap_mode="r")
        np.save(p / "hw.npy", hw)
        digits = [f"{i:05}" for i in range(how)]
        (p / "manifest.json").write_text(
            json.dumps(dict(collection="generated", groups=digits, ids=digits, n=how))
        )
        a, b, c, t = stats.process(
            p / "raw.npy",
            p,
            p / "check.json",
            {"collection": "generated", "logits": stats.arrayhash(z), "cut": 0.5},
            draws,
            918721,
        )
        rec = json.loads((p / "check.json").read_bytes())
        print(
            "stress arrays",
            how,
            draws,
            rec["P"],
            rec["N"],
            t,
            "seconds",
            round(time.monotonic() - start, 2),
            flush=True,
        )


def run():
    rng = np.random.default_rng(475)
    n_all = 0
    for r in range(4):
        count = 21
        truth = [
            rng.random((int(h), int(w))) < 0.1 if j % 3 else np.zeros((int(h), int(w)), bool)
            for j, (h, w) in enumerate(rng.integers(15, 345, (count, 2)))
        ]
        dims = [z.shape for z in truth]
        fg = np.array([n.encode_mask(a) for a in truth])
        size = stats.totals(dims)
        raw = rng.normal(-3, 3, size=(count, 256, 256)).astype("f")
        if r == 1:
            raw = np.round(raw, 1)
        if r == 2:
            raw.fill(0)
        if r == 3:
            raw *= 0.000001
        cut = 0.4
        rec, boot, rows = stats.audit(
            raw, fg, size, [f"p{i // 2}" for i in range(count)], 10, 104, cut
        )
        assert len(boot) == 11 and rec["operating"]["empty_reference"] == 7
        for i, (h, w) in enumerate(dims):
            pred = raw[i][n.owners(h)[:, None], n.owners(w)[None, :]]
            sample = truth[i]
            take = expit(pred.astype(float)) >= cut
            assert (
                rows["src_tp"][i] == (take & sample).sum()
                and rows["src_fp"][i] == (take & ~sample).sum()
            )
            pt = rec["cuts"]["0.01"]
            z = (pred > pt["logit"]) + pt["alpha"] * (pred == pt["logit"])
            assert abs(rows["roc_tp"][i] - z[sample].sum()) < 1e-7
            assert abs(rows["roc_fp"][i] - z[~sample].sum()) < 1e-7
            ids = rows["grid_id"][i]
            mask = n.owners(h, 16)[:, None] * 16 + n.owners(w, 16)[None, :] == ids
            assert rows["grid_pos"][i] == (sample & mask).sum()
            n_all += 1
    return n_all


if __name__ == "__main__":
    print("known reference cases", run())
    if len(sys.argv) > 1:
        stress(*map(int, sys.argv[1:]))
