from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys


def _bootstrap_repo_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "cf_cracksynth").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate project root.")


ROOT = _bootstrap_repo_root()

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from scipy.ndimage import binary_dilation, gaussian_filter  # noqa: E402

from cf_cracksynth.utils.paths import resolve_project_path, to_project_relative  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate lightweight counterfactual crack pairs by local blending.")
    parser.add_argument("--background-manifest", required=True)
    parser.add_argument("--mask-bank", default="data/mask_bank/cfd_train/metadata.jsonl")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--num-pairs", type=int, default=4000)
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def random_transform_mask(mask: np.ndarray, rng: random.Random) -> np.ndarray:
    k = rng.randrange(4)
    mask = np.rot90(mask, k)
    if rng.random() < 0.5:
        mask = np.fliplr(mask)
    if rng.random() < 0.5:
        mask = np.flipud(mask)

    max_shift = max(1, mask.shape[0] // 8)
    shift_y = rng.randint(-max_shift, max_shift)
    shift_x = rng.randint(-max_shift, max_shift)
    shifted = np.zeros_like(mask)
    src_y0 = max(0, -shift_y)
    src_y1 = min(mask.shape[0], mask.shape[0] - shift_y)
    dst_y0 = max(0, shift_y)
    dst_y1 = min(mask.shape[0], mask.shape[0] + shift_y)
    src_x0 = max(0, -shift_x)
    src_x1 = min(mask.shape[1], mask.shape[1] - shift_x)
    dst_x0 = max(0, shift_x)
    dst_x1 = min(mask.shape[1], mask.shape[1] + shift_x)
    shifted[dst_y0:dst_y1, dst_x0:dst_x1] = mask[src_y0:src_y1, src_x0:src_x1]
    return shifted


def inject_crack(background: Image.Image, mask: np.ndarray, rng: random.Random) -> tuple[Image.Image, Image.Image]:
    bg = np.asarray(background.convert("RGB"), dtype=np.float32)
    binary = mask > 0
    width = rng.choice([1, 1, 2, 2, 3])
    core = binary_dilation(binary, iterations=width)
    halo = gaussian_filter(core.astype(np.float32), sigma=rng.uniform(1.2, 2.6))
    if halo.max() > 0:
        halo = halo / halo.max()

    core_noise = rng.uniform(0.75, 1.15)
    darken = rng.uniform(0.45, 0.72)
    shadow = rng.uniform(0.08, 0.18)
    positive = bg.copy()
    positive *= (1.0 - shadow * halo[..., None])
    positive[core] *= darken * core_noise

    edge = binary_dilation(core, iterations=1) ^ core
    if edge.any() and rng.random() < 0.75:
        positive[edge] = positive[edge] * rng.uniform(0.92, 1.06) + rng.uniform(1.5, 5.0)

    positive += np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(1.0, 3.0), positive.shape)
    positive = np.clip(positive, 0, 255).astype(np.uint8)
    label = core.astype(np.uint8) * 255
    return Image.fromarray(positive, mode="RGB"), Image.fromarray(label, mode="L")


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)

    background_manifest = resolve_project_path(args.background_manifest, root=ROOT)
    mask_bank_path = resolve_project_path(args.mask_bank, root=ROOT)
    out_dir = resolve_project_path(args.out_dir, root=ROOT)

    backgrounds = load_jsonl(background_manifest)
    masks = load_jsonl(mask_bank_path)
    if not backgrounds:
        raise RuntimeError(f"No backgrounds found: {background_manifest}")
    if not masks:
        raise RuntimeError(f"No masks found: {mask_bank_path}")

    positive_dir = out_dir / "positive" / "images"
    negative_dir = out_dir / "negative" / "images"
    mask_dir = out_dir / "masks"
    for directory in (positive_dir, negative_dir, mask_dir):
        directory.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for index in range(1, args.num_pairs + 1):
            background_record = rng.choice(backgrounds)
            mask_record = rng.choice(masks)
            background = Image.open(resolve_project_path(background_record["image"], root=ROOT)).convert("RGB").resize(
                (args.image_size, args.image_size), Image.Resampling.BILINEAR
            )
            mask_image = Image.open(resolve_project_path(mask_record["mask"], root=ROOT)).convert("L").resize(
                (args.image_size, args.image_size), Image.Resampling.NEAREST
            )
            mask = random_transform_mask(np.asarray(mask_image) > 0, rng)
            if not mask.any():
                mask = np.asarray(mask_image) > 0

            positive, label = inject_crack(background, mask, rng)
            filename = f"{index:06d}.png"
            positive_path = positive_dir / filename
            negative_path = negative_dir / filename
            mask_path = mask_dir / filename
            positive.save(positive_path, compress_level=1)
            background.save(negative_path, compress_level=1)
            label.save(mask_path, compress_level=1)

            item = {
                "sample_id": f"{out_dir.name}/train/{index:06d}",
                "dataset": out_dir.name,
                "split": "train",
                "image": to_project_relative(positive_path, root=ROOT),
                "label": to_project_relative(mask_path, root=ROOT),
                "negative_image": to_project_relative(negative_path, root=ROOT),
                "background_sample_id": background_record.get("source_sample_id", background_record.get("sample_id")),
                "mask_id": mask_record.get("mask_id"),
                "metadata": {
                    "generator": "cf_copyblend",
                    "background_manifest": to_project_relative(background_manifest, root=ROOT),
                    "mask_bank": to_project_relative(mask_bank_path, root=ROOT),
                    "seed": args.seed,
                },
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps({
        "out_dir": str(out_dir),
        "manifest": str(manifest_path),
        "num_pairs": args.num_pairs,
        "backgrounds": len(backgrounds),
        "masks": len(masks),
    }, indent=2))


if __name__ == "__main__":
    main()


