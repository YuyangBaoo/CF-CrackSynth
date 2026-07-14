from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    gaussian_filter,
    label as connected_components,
)
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp


def find_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            return parent
    raise RuntimeError("Could not locate project root")


ROOT = find_root()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.project.paths import resolve_project_path, to_project_relative  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate source-isolated, native-crack-aware CF pairs.")
    parser.add_argument("--background-manifest", required=True)
    parser.add_argument("--mask-bank", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-pairs", type=int, required=True)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--teacher-size", type=int, default=256)
    parser.add_argument("--max-backgrounds", type=int, default=96)
    parser.add_argument("--seed", type=int, default=2029)
    parser.add_argument("--surface-mode", choices=["full", "road"], default="full")
    parser.add_argument("--road-model", default="nvidia/segformer-b0-finetuned-cityscapes-1024-1024")
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--ignore-threshold", type=float, default=0.10)
    parser.add_argument("--valid-threshold", type=float, default=0.05)
    parser.add_argument("--ignore-dilation", type=int, default=5)
    parser.add_argument("--support-clearance", type=int, default=8)
    parser.add_argument("--min-valid-fraction", type=float, default=0.35)
    parser.add_argument("--min-valid-surface-ratio", type=float, default=0.35)
    parser.add_argument("--min-road-fraction", type=float, default=0.05)
    parser.add_argument("--min-surface-overlap", type=float, default=0.98)
    parser.add_argument("--max-ignore-overlap", type=float, default=0.0)
    parser.add_argument("--max-placement-attempts", type=int, default=120)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_mask(mask: np.ndarray, path: Path) -> None:
    Image.fromarray(mask.astype(np.uint8) * 255, mode="L").save(path, compress_level=1)


def load_teacher(path: Path, device: torch.device) -> torch.nn.Module:
    model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1).to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    model.eval()
    return model


@torch.no_grad()
def predict_native_crack_probability(
    model: torch.nn.Module,
    image: Image.Image,
    teacher_size: int,
    output_size: int,
    device: torch.device,
) -> np.ndarray:
    array = np.asarray(image.resize((teacher_size, teacher_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None].to(device)
    predictions: list[torch.Tensor] = []
    for dims in ((), (3,), (2,), (2, 3)):
        value = torch.flip(tensor, dims=dims) if dims else tensor
        prob = torch.sigmoid(model(value))
        if dims:
            prob = torch.flip(prob, dims=dims)
        predictions.append(prob)
    conservative = torch.max(torch.stack(predictions, dim=0), dim=0).values
    resized = F.interpolate(conservative, size=(output_size, output_size), mode="bilinear", align_corners=False)
    return resized[0, 0].cpu().numpy()


class RoadSegmenter:
    def __init__(self, model_name: str, endpoint: str, device: torch.device) -> None:
        os.environ.setdefault("HF_ENDPOINT", endpoint)
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_name).to(device).eval()
        self.device = device
        labels = {int(key): str(value).lower() for key, value in self.model.config.id2label.items()}
        self.road_ids = [key for key, value in labels.items() if value == "road"]
        if not self.road_ids:
            raise RuntimeError(f"Road class not found in {labels}")

    @torch.no_grad()
    def __call__(self, image: Image.Image, size: int) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        logits = self.model(**inputs).logits
        logits = F.interpolate(logits, size=(size, size), mode="bilinear", align_corners=False)
        classes = logits.argmax(dim=1)[0].cpu().numpy()
        road = np.isin(classes, self.road_ids)
        road = binary_fill_holes(binary_closing(road, iterations=5))
        components, count = connected_components(road)
        if count:
            sizes = np.bincount(components.ravel())
            sizes[0] = 0
            road = components == int(np.argmax(sizes))
        if road.any():
            road = binary_erosion(road, iterations=3)
        return road.astype(bool)


def crop_nonempty_mask(mask: np.ndarray) -> np.ndarray | None:
    binary = mask > 0
    ys, xs = np.nonzero(binary)
    if not len(ys):
        return None
    return binary[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]


def transformed_patch(mask: np.ndarray, rng: random.Random, image_size: int, surface_mode: str) -> np.ndarray:
    image = Image.fromarray(mask.astype(np.uint8) * 255, mode="L")
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    image = image.rotate(rng.uniform(-180.0, 180.0), resample=Image.Resampling.NEAREST, expand=True)
    binary = crop_nonempty_mask(np.asarray(image) > 0)
    if binary is None:
        return np.zeros((1, 1), dtype=bool)
    fraction = rng.uniform(0.08, 0.28) if surface_mode == "road" else rng.uniform(0.20, 0.58)
    target_max = max(12, int(round(image_size * fraction)))
    height, width = binary.shape
    scale = target_max / max(height, width)
    new_width = max(2, int(round(width * scale)))
    new_height = max(2, int(round(height * scale)))
    value = Image.fromarray(binary.astype(np.uint8) * 255, mode="L").resize(
        (new_width, new_height), Image.Resampling.NEAREST
    )
    return np.asarray(value) > 0


def place_mask(
    source_mask: np.ndarray,
    surface: np.ndarray,
    ignore: np.ndarray,
    surface_mode: str,
    rng: random.Random,
    min_surface_overlap: float,
    max_ignore_overlap: float,
    attempts: int,
) -> tuple[np.ndarray, dict[str, float]] | None:
    height, width = surface.shape
    candidates = np.argwhere(surface & ~ignore)
    if not len(candidates):
        return None
    for _ in range(attempts):
        patch = transformed_patch(source_mask, rng, image_size=height, surface_mode=surface_mode)
        ph, pw = patch.shape
        if ph >= height or pw >= width or patch.sum() < 12:
            continue
        center_y, center_x = candidates[rng.randrange(len(candidates))]
        y0 = int(np.clip(center_y - ph // 2, 0, height - ph))
        x0 = int(np.clip(center_x - pw // 2, 0, width - pw))
        placed = np.zeros_like(surface, dtype=bool)
        placed[y0 : y0 + ph, x0 : x0 + pw] = patch
        core = binary_dilation(placed, iterations=rng.choice([1, 1, 2]))
        pixels = int(core.sum())
        if pixels < 20:
            continue
        surface_overlap = float((core & surface).sum() / pixels)
        ignore_overlap = float((core & ignore).sum() / pixels)
        if surface_overlap >= min_surface_overlap and ignore_overlap <= max_ignore_overlap:
            return core, {
                "surface_overlap": surface_overlap,
                "ignore_overlap": ignore_overlap,
                "positive_pixels": pixels,
                "bbox_height_fraction": float(ph / height),
                "bbox_width_fraction": float(pw / width),
            }
    return None


def inject_crack(background: Image.Image, core: np.ndarray, rng: random.Random) -> tuple[Image.Image, np.ndarray]:
    bg = np.asarray(background.convert("RGB"), dtype=np.float32)
    sigma = rng.uniform(1.0, 2.2)
    support_radius = max(4, int(math.ceil(3.0 * sigma)))
    support = binary_dilation(core, iterations=support_radius)
    halo = gaussian_filter(core.astype(np.float32), sigma=sigma)
    if halo.max() > 0:
        halo /= halo.max()
    halo[~support] = 0.0
    positive = bg.copy()
    positive *= 1.0 - rng.uniform(0.07, 0.15) * halo[..., None]
    positive[core] *= rng.uniform(0.40, 0.68)
    local_noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(0.5, 1.8), positive.shape)
    positive[support] += local_noise[support]
    return Image.fromarray(np.clip(positive, 0, 255).astype(np.uint8), mode="RGB"), support


def prepare_backgrounds(args: argparse.Namespace, device: torch.device) -> list[dict[str, Any]]:
    records = load_jsonl(resolve_project_path(args.background_manifest, root=ROOT))[: args.max_backgrounds]
    teacher = load_teacher(resolve_project_path(args.teacher_checkpoint, root=ROOT), device)
    road_segmenter = RoadSegmenter(args.road_model, args.hf_endpoint, device) if args.surface_mode == "road" else None
    prepared: list[dict[str, Any]] = []
    for record in records:
        image = Image.open(resolve_project_path(record["image"], root=ROOT)).convert("RGB").resize(
            (args.image_size, args.image_size), Image.Resampling.BILINEAR
        )
        probability = predict_native_crack_probability(teacher, image, args.teacher_size, args.image_size, device)
        ignore = binary_dilation(probability >= args.ignore_threshold, iterations=args.ignore_dilation)
        surface = road_segmenter(image, args.image_size) if road_segmenter else np.ones_like(ignore, dtype=bool)
        # The negative supervision region must be strictly disjoint from the
        # conservative native-crack ignore band.  Placement is further inset
        # so the full intervention halo, not only its centreline, stays clear.
        valid = surface & (probability <= args.valid_threshold) & (~ignore)
        valid_surface_ratio = float(valid.sum() / max(1, int(surface.sum())))
        placement_surface = binary_erosion(valid, iterations=args.support_clearance)
        placement_ignore = binary_dilation(ignore, iterations=args.support_clearance)
        surface_fraction = float(surface.mean())
        valid_fraction = float(valid.mean())
        if args.surface_mode == "road":
            if surface_fraction < args.min_road_fraction or valid_surface_ratio < args.min_valid_surface_ratio:
                continue
        elif valid_fraction < args.min_valid_fraction:
            continue
        if int(placement_surface.sum()) < 64:
            continue
        prepared.append(
            {
                "record": record,
                "image": image,
                "probability": probability,
                "ignore": ignore,
                "surface": surface,
                "placement_surface": placement_surface,
                "placement_ignore": placement_ignore,
                "valid": valid,
                "surface_fraction": surface_fraction,
                "valid_fraction": valid_fraction,
                "valid_surface_ratio": valid_surface_ratio,
            }
        )
    if not prepared:
        raise RuntimeError("No backgrounds passed native-crack/surface gating")
    return prepared


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backgrounds = prepare_backgrounds(args, device)
    masks = load_jsonl(resolve_project_path(args.mask_bank, root=ROOT))
    source_masks: list[tuple[dict[str, Any], np.ndarray]] = []
    for record in masks:
        mask = crop_nonempty_mask(np.asarray(Image.open(resolve_project_path(record["mask"], root=ROOT)).convert("L")) > 0)
        if mask is not None:
            source_masks.append((record, mask))
    if not source_masks:
        raise RuntimeError("Mask bank contains no non-empty masks")

    out_dir = resolve_project_path(args.out_dir, root=ROOT)
    directories = {
        "positive": out_dir / "positive/images",
        "negative": out_dir / "negative/images",
        "label": out_dir / "masks",
        "valid": out_dir / "valid_masks",
        "ignore": out_dir / "ignore_masks",
        "support": out_dir / "support_masks",
        "surface": out_dir / "surface_masks",
    }
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)

    output_rows: list[dict[str, Any]] = []
    attempts = 0
    max_attempts = args.num_pairs * 400
    while len(output_rows) < args.num_pairs and attempts < max_attempts:
        attempts += 1
        background = backgrounds[rng.randrange(len(backgrounds))]
        mask_record, source_mask = source_masks[rng.randrange(len(source_masks))]
        placement = place_mask(
            source_mask,
            surface=background["placement_surface"],
            ignore=background["placement_ignore"],
            surface_mode=args.surface_mode,
            rng=rng,
            min_surface_overlap=args.min_surface_overlap,
            max_ignore_overlap=args.max_ignore_overlap,
            attempts=args.max_placement_attempts,
        )
        if placement is None:
            continue
        core, placement_metrics = placement
        positive, support = inject_crack(background["image"], core, rng)
        support_pixels = max(1, int(support.sum()))
        support_surface_overlap = float((support & background["surface"]).sum() / support_pixels)
        support_ignore_overlap = float((support & background["ignore"]).sum() / support_pixels)
        support_valid_overlap = float((support & background["valid"]).sum() / support_pixels)
        if support_surface_overlap < 1.0 or support_ignore_overlap > 0.0 or support_valid_overlap < 1.0:
            continue
        index = len(output_rows) + 1
        filename = f"{index:06d}.png"
        paths = {key: value / filename for key, value in directories.items()}
        positive.save(paths["positive"], compress_level=1)
        background["image"].save(paths["negative"], compress_level=1)
        save_mask(core, paths["label"])
        save_mask(background["valid"], paths["valid"])
        save_mask(background["ignore"], paths["ignore"])
        save_mask(support, paths["support"])
        save_mask(background["surface"], paths["surface"])
        row = {
            "sample_id": f"{out_dir.name}/train/{index:06d}",
            "dataset": out_dir.name,
            "split": "train",
            "image": to_project_relative(paths["positive"], root=ROOT),
            "label": to_project_relative(paths["label"], root=ROOT),
            "negative_image": to_project_relative(paths["negative"], root=ROOT),
            "valid_mask": to_project_relative(paths["valid"], root=ROOT),
            "ignore_mask": to_project_relative(paths["ignore"], root=ROOT),
            "support_mask": to_project_relative(paths["support"], root=ROOT),
            "surface_mask": to_project_relative(paths["surface"], root=ROOT),
            "background_sample_id": background["record"].get("source_sample_id", background["record"].get("sample_id")),
            "mask_id": mask_record.get("mask_id", mask_record.get("sample_id")),
            "metadata": {
                "generator": "safe_cf_copyblend_v6",
                "teacher_checkpoint": args.teacher_checkpoint,
                "surface_mode": args.surface_mode,
                "ignore_threshold": args.ignore_threshold,
                "valid_threshold": args.valid_threshold,
                "surface_fraction": background["surface_fraction"],
                "valid_fraction": background["valid_fraction"],
                "valid_surface_ratio": background["valid_surface_ratio"],
                **placement_metrics,
                "support_surface_overlap": support_surface_overlap,
                "support_ignore_overlap": support_ignore_overlap,
                "support_valid_overlap": support_valid_overlap,
                "seed": args.seed,
            },
        }
        output_rows.append(row)

    if len(output_rows) != args.num_pairs:
        raise RuntimeError(f"Generated {len(output_rows)} / {args.num_pairs} pairs after {attempts} attempts")
    manifest = out_dir / "manifest.jsonl"
    with manifest.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    qc = {
        "status": "passed",
        "pairs": len(output_rows),
        "attempts": attempts,
        "background_candidates": len(backgrounds),
        "source_masks": len(source_masks),
        "surface_mode": args.surface_mode,
        "min_surface_overlap": min(row["metadata"]["surface_overlap"] for row in output_rows),
        "max_ignore_overlap": max(row["metadata"]["ignore_overlap"] for row in output_rows),
        "min_support_surface_overlap": min(
            row["metadata"]["support_surface_overlap"] for row in output_rows
        ),
        "max_support_ignore_overlap": max(
            row["metadata"]["support_ignore_overlap"] for row in output_rows
        ),
        "min_valid_fraction": min(row["metadata"]["valid_fraction"] for row in output_rows),
        "min_valid_surface_ratio": min(
            row["metadata"]["valid_surface_ratio"] for row in output_rows
        ),
        "min_support_valid_overlap": min(
            row["metadata"]["support_valid_overlap"] for row in output_rows
        ),
        "device": str(device),
        "target_labels_used": False,
    }
    (out_dir / "qc.json").write_text(json.dumps(qc, indent=2), encoding="utf-8")
    print(json.dumps({"out_dir": str(out_dir), "manifest": str(manifest), **qc}, indent=2))


if __name__ == "__main__":
    main()
