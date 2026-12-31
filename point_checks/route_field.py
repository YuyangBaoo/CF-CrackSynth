"""Apply the eight-mask model to one field check sheet or replicate the example."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import context_fit, detectors, field, fit, fixed_count, prediction, sam_train
from . import route_maps as rm
from .audit import probability, quantize
from .files import read, verify
from .proposal import areas


def check(root, seed):
    home = Path(__file__).parent
    for manifest, stem, sub in [
        ("routed.sha256", f"return_{seed}", "routed"),
        ("AdditionalStates.sha256", f"sam_decoder_{seed}", "sam_tuned"),
    ]:
        pairs = set()
        for row in (home / manifest).read_text(encoding="utf8").splitlines():
            h, key = row.split()
            p = Path(key)
            if p.stem == stem and (p.parent == Path(".") or p.parent.name == sub):
                verify(root / sub / p.name, h)
                pairs.add(p.suffix)
        if pairs != {".pt", ".json"}:
            raise ValueError("Missing model identity")


@torch.inference_mode()
def masks(root, sam, seed, rgb, z, loc, y, group):
    device = "cuda"
    assert len(y) == rm.K == len(loc.cell) and rm.B == 8
    check(root, seed)
    enc = detectors.sam(sam, device)
    model = enc.model
    net = sam_train.load_state(model.sam_mask_decoder, root / "sam_tuned", seed)
    update = context_fit.restore(root / "routed", "return", seed)
    c = prediction.pack([loc], [y], device)
    g = torch.as_tensor(group.astype("int64"), device=device).reshape(1, -1) % 128
    assert (g.gather(1, c.cell) == torch.arange(128, device=device)).all()
    features = rm.embed(enc, rgb[None])
    base = torch.as_tensor(z.astype("float32").mean(0), device=device)[None]
    masks = rm.context(model, net, features, base, c.cell, c.y, 8)
    assert masks.shape == (1, 8, 256, 256)
    prof = prediction.prepare_features(rgb[None], z[None], device)
    code = rm.correct({"return": update}, masks, prof, c, g)["return"]
    return quantize(code[0].cpu().numpy()), quantize(masks[0].cpu().numpy())


def apply(folder, answers, work, sam, seed):
    meta = read(folder / "survey.json")
    if not meta.get("fixed") or meta.get("expected") != 128:
        raise ValueError("Use a fixed 128-check work order")
    verify(folder / "inputs.npz", meta["inputs"])
    with np.load(folder / "inputs.npz") as x:
        rgb, z = x["rgb"], x["z"]
    shape = meta["height"], meta["width"]
    group, loc = field.design(meta["uid"], shape, z, 128, meta["draw"], True)
    y = field.replies(answers, meta["uid"], loc)
    base = quantize(z.astype("float32").mean(0))
    code, _ = masks(work, sam, seed, rgb, z, loc, y, group)
    audit = fixed_count.audit(areas(shape), base, code, loc, y)
    return field.deliver(folder, answers, seed, meta, loc, y, base, code, audit, prefix="eight")


def example(image, mask, checkpoint, work, sam, dest):
    uid, shape, rgb, z = field.from_photo(image, checkpoint, "cuda")
    assert uid == "eddabace9b064a519664856c2d5feb4c1d442844bdd762068ade9eeba50e555a"
    grp, loc = fixed_count.plan(shape, z, 128, "interlace-v1|uk|" + uid + "|count-128-0")
    with Image.open(mask) as f:
        label = np.asarray(f.convert("L"))
        assert label.shape == shape and np.isin(label, [0, 255]).all()
        y = label.ravel()[loc.pixel] // 255
    out, context = masks(work, sam, 0, rgb, z, loc, y, grp)
    # B is the same physical query as the 58th entry of the independent work order.
    prior = field.draw(uid, shape, z, 128, 0)
    j = 57
    k = int(prior.cell[j])
    assert k == 41606 and prior.pixel[j] == 7618104 and prior.pixel[j] not in loc.pixel
    row = int(grp.ravel()[k] % 8)
    v = float(probability(context[row]).ravel()[k])
    r = float(probability(out).ravel()[k])
    print("Group", int(grp.ravel()[k]) + 1, "block", row + 1, "before", v, "after", r)
    with dest.open("xb") as f:
        np.savez_compressed(
            f,
            uid=uid,
            group=grp,
            site=loc.pixel,
            ix=loc.cell,
            y=y,
            masks=context,
            **{"return": out},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="step", required=True)
    a = sub.add_parser("apply")
    for name in ("folder", "answers", "work", "sam"):
        a.add_argument(name, type=Path)
    a.add_argument("--seed", choices=(0, 1, 2), type=int, default=0)
    b = sub.add_parser("example")
    for name in ("image", "mask", "checkpoint", "work", "sam", "dest"):
        b.add_argument(name, type=Path)
    v = vars(p.parse_args())
    fit.setup(0)
    if v.pop("step") == "apply":
        print("Saved", apply(**v))
    else:
        example(**v)
