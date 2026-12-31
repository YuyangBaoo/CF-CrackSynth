"""Image-only model outputs. No reference member is opened by this program."""

import argparse
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from .design import DATASETS, PRIMARY, SEEDS
from .detectors import five_logits, umit
from .files import array_digest, file_sha, read, save
from .fit import setup
from .inventory import load


def state_digest(state):
    h = sha256()
    for k, v in sorted(state.items()):
        h.update(
            k.encode()
            + b"\0"
            + str(v.dtype).encode()
            + b"\0"
            + str(tuple(v.shape)).encode()
            + b"\0"
        )
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def restore(root, seed, device):
    import segmentation_models_pytorch as smp

    models = []
    with Path(__file__).with_name("anchors.csv").open(encoding="utf8", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["seed"]) != seed:
                continue
            path = root / r["source"] / str(seed) / "anchor.pt"
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state_digest(state) != r["state_sha256"]:
                raise ValueError("Wrong real-source checkpoint " + str(path))
            net = smp.Unet(
                encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1
            )
            net.load_state_dict(state, strict=True)
            models.append(net.to(device).eval().requires_grad_(False))
    assert len(models) == 5
    return models


@torch.inference_mode()
def real(models, rgb, device):
    x = torch.as_tensor(np.array(rgb), device=device)
    out = []
    for block in x.split(12):
        im = (block.permute(0, 3, 1, 2).float() / 255.0).contiguous()
        out.append(torch.cat([net(im).half() for net in models], 1).cpu().numpy())
    return np.concatenate(out)


def get(path, key="prior"):
    title = read(path / (key + ".json"))
    assert title["index"] == file_sha(path / "index.json") and key == title["key"]
    a = np.load(path / (key + ".npy"), mmap_mode="r")
    if array_digest(a) != title["values"]:
        raise IOError("Unexpected detector response")
    return a


def store(path, key, z):
    if not np.isfinite(z).all():
        raise ValueError("Invalid prior")
    assert z.shape[1:] == (5, 256, 256) and z.dtype == np.float16
    np.save(path / (key + ".npy"), z)
    data = dict(key=key, index=file_sha(path / "index.json"), n=len(z), values=array_digest(z))
    save(path / (key + ".json"), data)
    print(path.name, key, len(z), data["values"], flush=True)


def build(root, panels, checkpoint, anchors, device, only="all"):
    setup(0)
    if only in ("prior", "all"):
        net = umit(checkpoint, device)
        for k in panels:
            path = root / k
            _, rgb = load(path)
            store(path, "prior", five_logits(net, np.array(rgb)))
        del net
    if only in ("alternate", "all") and any(k in PRIMARY for k in panels):
        for seed in SEEDS:
            models = restore(anchors, seed, device)
            for k in panels:
                if k not in PRIMARY:
                    continue
                path = root / k
                _, rgb = load(path)
                store(path, "alt" + str(seed), real(models, rgb, device))
            del models


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surveys", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("anchors", type=Path)
    p.add_argument("--panels", nargs="+", default=DATASETS)
    p.add_argument("--only", choices=["all", "prior", "alternate"], default="all")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    build(args.surveys, args.panels, args.checkpoint, args.anchors, args.device, args.only)
