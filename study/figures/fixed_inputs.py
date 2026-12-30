"""Validate the original inputs for the intervention and the two historical examples."""

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

from common import DRAWDIR, S, read, rows


def sha(a):
    return hashlib.sha256(a).hexdigest()


def raw_dir():
    if "CP_ORIGINALS" not in os.environ:
        raise ValueError(
            "Set CP_ORIGINALS to the original source and evaluation data folder."
        )
    path = Path(os.environ["CP_ORIGINALS"]).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def load(uid, label=False):
    idx = rows(S / "catalog/CPENG9187-INDEX.csv")
    [r] = [z for z in idx if z["uid"] == uid]
    src = Path(r["source_label" if label else "source_image"]).name
    item = raw_dir() / src
    assert sha(item.read_bytes()) == r["raw_mask_sha" if label else "raw_image_sha"], (
        src
    )
    mode = Image.Resampling
    with Image.open(item) as im:
        dims = (int(r["w"]), int(r["h"]))
        if label:
            assert r["dataset"] in ("cracktree260", "crack500", "crackls315")
            y = (np.asarray(im.convert("L")) > 0).astype(np.uint8)
            a = Image.fromarray(y).resize(dims, mode.NEAREST)
            assert sha((np.asarray(a) > 0).tobytes()) == r["binary"]
            return np.asarray(a.resize((256, 256), mode.NEAREST)) > 0
        a = im.convert("RGB").resize(dims, mode.BILINEAR)
        assert sha(a.tobytes()) == r["rgb"]
        return np.asarray(a)


def pair():
    import sys

    sys.path.insert(0, str(S))
    import replay_pairs as rp

    rr = rp.groups()["A/rank/crackls315_to_cfd"][28]
    assert rr["background_id"] == "cfd/train/000054" and int(rr["number"]) == 29
    assert rr["source_id"] == "crackls315/train/000074"
    assert rr["fingerprint"] == read(DRAWDIR / "worked.json")["fingerprint"]
    rp.libraries()
    data = rp.Originals(
        raw=None, image=raw_dir() / "094.jpg", mask=raw_dir() / "0071-1.bmp"
    )
    data.inventory([rr])
    with np.load(S / "pair_records/eligibility.npz", allow_pickle=False) as f:
        example = rp.regenerate(rr, f["v"], data)
    a, b = example["images"][:2]
    assert np.array_equal(
        a,
        np.asarray(
            Image.fromarray(load(rr["background_id"])).resize(
                (256, 256), Image.Resampling.BILINEAR
            )
        ),
    )
    assert np.array_equal(a[~example["support"]], b[~example["support"]])
    assert example["placement"].sum() == 63131 and example["support"].sum() == 906
    assert example["core"].sum() == 146
    return example


def test_example(target, method, seed=1):
    case = {"crack500": "000800", "cracktree260": "000021"}[target]
    uid = f"{target}/test/{case}"
    [example] = [
        r
        for r in rows(DRAWDIR / "fixed_cases.csv")
        if r["uid"] == uid and r["method"] == method and int(r["seed"]) == seed
    ]
    with np.load(DRAWDIR / "decisions.npz", allow_pickle=False) as f:
        prediction = np.unpackbits(f[example["mask_key"]], axis=1).astype(bool)
    assert prediction.shape == (256, 256)
    assert sha(prediction.tobytes()) == example["mask_sha256"]
    gt = load(uid, True)
    assert (gt & prediction).sum() == int(example["tp"])
    assert (gt & ~prediction).sum() == int(example["fn"])
    assert (~gt & prediction).sum() == int(example["fp"])
    assert (~gt & ~prediction).sum() == int(example["tn"])
    assert 100 * int(example["target_fp"]) <= int(example["nneg"])
    return gt, prediction, example


def study_pair():
    import sys

    sys.path.insert(0, str(S))
    import replay_pairs as rp
    from common import B
    from rep.view_profiles import load as training

    row, valid, native, _ = training(B / "cases", 50)
    rp.libraries()

    class Replay(rp.Originals):
        def rgb(self, uid):
            assert uid == row["background_id"] == "cif/2928"
            return native

    inputs = Replay(mask=raw_dir() / "6309.bmp")
    inputs.inventory([row])
    assert row["source_id"] == "cracktree260/train/000152"
    store = B / "rep/data/external_masks.npz"
    with np.load(store, allow_pickle=False) as f:
        r = rp.regenerate(row, f["placement"], inputs)
    assert np.array_equal(valid, r["placement"])
    assert r["core"][177, 188] and np.array_equal(
        r["images"][:2, 177, 188].sum(1), [538, 196]
    )
    return r
