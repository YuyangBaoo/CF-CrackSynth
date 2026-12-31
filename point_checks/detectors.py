"""Frozen reference detectors. Checkpoint files are obtained separately from their providers."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .network import GRID, VIEWS

UMIT_SHA = "8be0ec64b6aa405a01e2fca5611c7f7e125af081767d50ef30b7e1af7d990c79"
SAM_SHA = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"


def check_digest(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError("Unexpected checkpoint digest")


def umit(path, device="cuda"):
    import segmentation_models_pytorch as smp

    check_digest(path, UMIT_SHA)
    model = smp.Unet("mit_b4", encoder_weights=None, in_channels=3, classes=1)
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("unet."): v for k, v in state.items()}, strict=True)
    return model.to(device).eval().requires_grad_(False)


def sam(path, device="cuda"):
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    check_digest(path, SAM_SHA)
    model = build_sam2(
        "configs/sam2.1/sam2.1_hiera_s.yaml",
        str(path),
        device=device,
        apply_postprocessing=False,
    )
    return SAM2ImagePredictor(model.eval().requires_grad_(False))


def field_of_view(model, x, v):
    B, C, H, W = x.shape
    out = model(
        F.interpolate(x, size=(v, v), mode="bilinear", align_corners=False, antialias=True)
        if v != H
        else x
    )
    if v != H:
        out = F.interpolate(out.float(), size=(H, W), mode="bilinear", align_corners=False)
    return out.float()


@torch.inference_mode()
def five_logits(model, images):
    """Input is 256 x 256 uint8 RGB. Round each logit once to binary16 for caching."""
    a = torch.as_tensor(images, device=next(model.parameters()).device)
    assert a.dtype == torch.uint8 and a.shape[1:] == (GRID, GRID, 3)
    out = []
    for scale in VIEWS:
        values = []
        for part in a.split(max(1, min(12, int(18 * (GRID / scale) ** 2)))):
            rgb = (part.permute(0, 3, 1, 2).float() / 255.0).contiguous()
            z = field_of_view(model, rgb, scale)
            values.append(z[:, 0].half())
        out.append(torch.cat(values, 0))
    return torch.stack(out, 1).cpu().numpy()


@torch.inference_mode()
def prompts(model, images, cells, replies, prior, modes=("guided", "points")):
    """One foreground class containing every crack, all checks in one prompt.
    Native checks are represented at the same grid-cell centres as in the correction module.
    """
    model.set_image_batch([np.ascontiguousarray(v) for v in images])
    xy = [np.stack([v % GRID, v // GRID], 1).astype("float32") for v in cells]
    labels = [np.asarray(v, dtype="int32") for v in replies]
    maps = {}
    for mode in modes:
        if mode not in ("points", "guided", "prior"):
            raise KeyError(mode)
        a = model.predict_batch(
            point_coords_batch=None if mode == "prior" else xy,
            point_labels_batch=None if mode == "prior" else labels,
            mask_input_batch=None
            if mode == "points"
            else [v[None].astype("float32") for v in prior],
            multimask_output=False,
            return_logits=True,
        )
        maps[mode] = np.stack(a[0])[:, 0]
    return maps
