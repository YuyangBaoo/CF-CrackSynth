from __future__ import annotations

import argparse
import csv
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
from skimage.filters import sobel  # noqa: E402
import torch  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402

from cf_cracksynth.utils.paths import resolve_project_path, to_project_relative  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mine hard-negative target-domain backgrounds.")
    parser.add_argument("--model", required=True, help="Path to a baseline U-Net checkpoint.")
    parser.add_argument("--target-manifest", default="database/canonical/manifests/s2ds_crack.jsonl")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out-dir", default="data/background_pool/s2ds_crack")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--top-k", type=int, default=200)
    parser.add_argument("--random-k", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_manifest(path: str) -> list[dict]:
    manifest = resolve_project_path(path, root=ROOT)
    records: list[dict] = []
    with manifest.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def load_model(path: Path, device: torch.device) -> torch.nn.Module:
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(device)
    state = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model


def center_crop_or_resize(image: Image.Image, size: int) -> Image.Image:
    if image.width < size or image.height < size:
        return image.resize((size, size), Image.Resampling.BILINEAR)
    left = (image.width - size) // 2
    top = (image.height - size) // 2
    return image.crop((left, top, left + size, top + size))


@torch.no_grad()
def score_image(model: torch.nn.Module, image: Image.Image, image_size: int, device: torch.device) -> dict[str, float]:
    resized = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)[None, ...].to(device)
    prob = torch.sigmoid(model(tensor))[0, 0].detach().cpu().numpy()

    gray = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0
    edge_density = float(np.mean(sobel(gray)))
    uncertainty = float(np.mean(prob * (1.0 - prob)))
    pred_area = float(np.mean(prob >= 0.5))
    mean_prob = float(np.mean(prob))

    # Prefer crack-like confounders: textured/linear, uncertain, and not trivially all-crack.
    area_penalty = max(0.0, pred_area - 0.08) * 2.0
    hard_score = uncertainty + edge_density + min(pred_area, 0.08) - area_penalty
    return {
        "hard_score": hard_score,
        "edge_density": edge_density,
        "uncertainty": uncertainty,
        "pred_area": pred_area,
        "mean_prob": mean_prob,
    }


def save_selected(records: list[dict], out_dir: Path, subset: str, patch_size: int) -> None:
    image_dir = out_dir / subset / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / subset / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records, start=1):
            image = Image.open(resolve_project_path(record["image"], root=ROOT)).convert("RGB")
            patch = center_crop_or_resize(image, patch_size)
            filename = f"{index:06d}.png"
            out_path = image_dir / filename
            patch.save(out_path)
            item = {
                "sample_id": f"{subset}/{index:06d}",
                "subset": subset,
                "image": to_project_relative(out_path, root=ROOT),
                "source_sample_id": record["sample_id"],
                "source_image": record["image"],
                "scores": record.get("scores", {}),
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = resolve_project_path(args.out_dir, root=ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [record for record in load_manifest(args.target_manifest) if record["split"] == args.split]
    if not records:
        raise RuntimeError(f"No target records for split={args.split}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(resolve_project_path(args.model, root=ROOT), device=device)

    scored: list[dict] = []
    for record in records:
        image = Image.open(resolve_project_path(record["image"], root=ROOT)).convert("RGB")
        scores = score_image(model, image, image_size=args.image_size, device=device)
        item = dict(record)
        item["scores"] = scores
        scored.append(item)

    scored.sort(key=lambda item: item["scores"]["hard_score"], reverse=True)
    hard = scored[: args.top_k]
    random_pool = list(scored)
    random.Random(args.seed).shuffle(random_pool)
    random_selected = random_pool[: args.random_k]

    save_selected(hard, out_dir=out_dir, subset="hard", patch_size=args.patch_size)
    save_selected(random_selected, out_dir=out_dir, subset="random", patch_size=args.patch_size)

    with (out_dir / "scores.csv").open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["rank", "sample_id", "image", "hard_score", "edge_density", "uncertainty", "pred_area", "mean_prob"]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rank, record in enumerate(scored, start=1):
            row = {"rank": rank, "sample_id": record["sample_id"], "image": record["image"]}
            row.update(record["scores"])
            writer.writerow(row)

    print(json.dumps({
        "out_dir": str(out_dir),
        "input_records": len(records),
        "hard": len(hard),
        "random": len(random_selected),
        "device": str(device),
    }, indent=2))


if __name__ == "__main__":
    main()


