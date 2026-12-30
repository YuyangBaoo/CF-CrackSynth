"""Small simulated end-to-end test, with deliberately tied scores, of the survey reader,
masked comparison, two releases, and a disjoint-block replay. It loads no real data or networks.
"""

from pathlib import Path
from tempfile import TemporaryDirectory
import sys, os, types
from unittest.mock import patch
import numpy as np
import shutil
import contextlib
from one_identity import save, load, digest
from native_scores import owners, encode_mask
from survey_inputs import addresses
from field_stats import totals, arrayhash
import area_rank as ar
import survey_blind as sb
from survey_report import report
from survey_verify import PAIRS


def run():
    code = Path(__file__).resolve().parent
    with TemporaryDirectory() as temp, contextlib.chdir(temp):
        for f in ("survey_run.py", "survey_pair.py", "rank_envelope.py", "survey_blind.py"):
            shutil.copyfile(code / f, f)
        root = Path("audit_inputs")
        root.mkdir()
        rec = {"test": {}}
        cases = {}
        rng = np.random.default_rng(51113)
        for d, size in [("tunnel", (256, 256)), ("sz", (513, 259))]:
            home = root / d
            home.mkdir()
            hw = np.array([size] * 4, np.int32)
            t = totals(hw)
            labels = rng.random((4, *size)) < 0.022
            pos = np.array([encode_mask(v) for v in labels])
            np.save(home / "pos.npy", pos)
            records = {
                "groups": list("abcd"),
                "rows": [{"source": {"fold": z}} for z in ["inspect", "later"] * 2],
            }
            save(home / "manifest.json", records)
            refs = {"pos.npy": digest(home / "pos.npy")}
            for name, idx, s in [
                ("probes", np.arange(4), sb.STREAM[d]),
                ("inspect", np.array([0, 2]), sb.STREAM[d] + 100),
            ]:
                ids, i, p = addresses(hw[idx], s)
                b = labels.reshape(4, -1)[idx[i], p]
                np.savez(home / (name + ".npz"), ids=ids, labels=b, seed=np.array(s, np.int64))
                refs[name + ".npz"] = digest(home / (name + ".npz"))
            rec["test"][d] = {
                "reference": refs,
                "manifest": digest(home / "manifest.json"),
                "inspect": 2,
            }
            scores = {}
            for arm in sorted({a for v in PAIRS.values() for a in v}):
                scores[arm] = (
                    rng.integers(-8, 9, size=(4, 256, 256)) + (pos > 0) * rng.integers(0, 6)
                ).astype(np.float32)
            cases[d] = pos, t, scores
        save(root / "record.json", rec)
        sha = digest(root / "record.json")
        ref = {k: {} for k in ("all", "inspect", "later")}

        def roster(d, _):
            return root / d, rec["test"][d]["manifest"], None, None

        def grid(folder, manifest, d):
            return np.zeros((4, 256, 256, 3), np.uint8), cases[d][1]

        def models(d, old, book, arms):
            return {
                f"{j}_{i}_" + arm: (
                    "simulated",
                    None,
                    dict(source=str(j), seed=i, tensor=arm, arm=arm),
                )
                for arm in arms
                for j in range(5)
                for i in range(3)
            }

        lib = types.ModuleType("anchors")
        lib.setup = lambda _: None

        def generate(key, state, folder, x):
            return cases[d][2][state["arm"]].copy()

        for d in cases:
            with (
                patch.dict(sys.modules, anchors=lib),
                patch.multiple(
                    sb, models=models, grid_and_area=grid, roster=roster, output=generate
                ),
            ):
                sb.run("trial", d, sha)
            pos, t, scores = cases[d]
            for scope, idx in [
                ("all", slice(None)),
                ("inspect", slice(0, None, 2)),
                ("later", slice(1, None, 2)),
            ]:
                entries = {}
                for a, x in scores.items():
                    if scope != "all" and a not in PAIRS["direct"]:
                        continue
                    h, w = ar.evaluate(x[idx], pos[idx], t[idx])
                    for j in range(5):
                        for i in range(3):
                            entry = dict(
                                h,
                                identity=rec["test"][d]["manifest"],
                                model=dict(
                                    source=str(j),
                                    seed=i,
                                    arm=a,
                                    tensor=a,
                                    scope="simulated",
                                    logits=arrayhash(x[idx]),
                                ),
                            )
                            entries[f"{j}_{i}_" + a] = entry
                ref[scope][d] = entries
        save("full.json", ref)
        report("trial", "first")
        report("trial", "second", "full.json")
        assert digest("first/receipts.json") == digest("second/receipts.json")
        print("Verified all synthetic survey responses.")


if __name__ == "__main__":
    run()
