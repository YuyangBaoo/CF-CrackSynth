"""Run one archived small model, on CPU, without the training archive or a network."""

import argparse
import hashlib
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.special import expit
import torch

from check_fits import HERE, checked_package, verified_state

sys.path[:0] = [str(HERE / p) for p in ("records/core", "registration", "records")]
import material
import paired_changes


def detector(archive, entry):
    state = verified_state(archive, entry)
    net = material.model()
    net.load_state_dict(state, strict=True)
    return net.cpu().eval()


def load_image(file):
    with Image.open(file) as image:
        rgb = image.convert("RGB")
        grid = rgb.resize((256, 256), Image.Resampling.BILINEAR)
        dimensions = [rgb.height, rgb.width]
    return np.array(grid, dtype=np.uint8), dimensions


@torch.inference_mode()
def forward(net, fit, rgb):
    # As in registration/paired_changes.py from_uint(..., "hybrid", True)
    # but without the explicit move to CUDA. Quantize the view before inference.
    x = material.image_tensor(rgb[None], "cpu")
    bank = paired_changes.rep(x, fit["view"]).mul(255).round().byte()
    raw = net(bank.contiguous().float().div_(255))[0, 0].numpy().copy()
    if raw.shape != (256, 256) or not np.isfinite(raw).all():
        raise ValueError("Invalid score grid")
    threshold = float(fit["source_val"]["threshold"])
    cutoff = math.log(threshold / (1 - threshold))
    return dict(logits=raw, probability=expit(raw.astype(np.float64)),
                source_mask=raw.astype(np.float64) >= cutoff,
                source_cut=threshold, source_logit=cutoff, view=fit["view"],
                state=fit["state"], arm=fit["arm"], source=fit["source"],
                seed=fit["seed"], grid_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Original ZIP of fitted models.")
    parser.add_argument("--key", help="Fit name such as 0_0_union. Omit to list models.")
    parser.add_argument("--image", type=Path, help="One image file.")
    parser.add_argument("--out", type=Path, help="A new .npz file for the 256 by 256 outputs.")
    args = parser.parse_args()
    if any((args.image, args.out, args.key)) and not all((args.image, args.out, args.key)):
        parser.error("For prediction, supply --image, --out and --key together.")
    if args.out and (args.out.exists() or args.out.suffix.lower() != ".npz"):
        parser.error("Choose a new .npz output path.")
    torch.set_num_threads(1)
    with checked_package(args.archive) as (z, fits):
        if not args.key:
            print("\n".join(sorted(fits)))
            return
        if args.key not in fits:
            parser.error("Choose a fit in this ZIP: " + ", ".join(sorted(fits)))
        entry = fits[args.key]
        net = detector(z, entry)
        grid, hw = load_image(args.image)
        result = forward(net, entry[0], grid)
        with args.out.open("xb") as f:
            np.savez_compressed(f, input_hw=hw, key=args.key, **result)
        print(args.out, args.key, "source probability threshold", result["source_cut"])
        print("The operating mask uses the source threshold. The target FPR is unknown.")


if __name__ == "__main__":
    main()
