from __future__ import annotations

import argparse
import csv
import json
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
from scipy.ndimage import binary_dilation  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402

from cf_cracksynth.utils.paths import resolve_project_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate one saved segmentation checkpoint on multiple canonical target manifests."
    )
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--target",
        action="append",
        required=True,
        help="Target in the form dataset_name=path/to/manifest.jsonl. Repeat for multiple targets.",
    )
    parser.add_argument("--out-csv", default="")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--thresholds",
        default="0.10,0.15,0.20,0.25,0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70,0.75,0.80,0.85,0.90",
    )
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


def filter_split(records: list[dict], split: str) -> list[dict]:
    return [record for record in records if record.get("split") == split]


class CrackDataset(Dataset):
    def __init__(self, records: list[dict], image_size: int) -> None:
        self.records = records
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        image = Image.open(resolve_project_path(record["image"], root=ROOT)).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        label = Image.open(resolve_project_path(record["label"], root=ROOT)).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        label_array = (np.asarray(label) > 0).astype(np.float32)
        return torch.from_numpy(image_array).permute(2, 0, 1), torch.from_numpy(label_array)[None, ...]


def make_loader(records: list[dict], image_size: int, batch_size: int, workers: int) -> DataLoader:
    return DataLoader(
        CrackDataset(records, image_size=image_size),
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    return binary_dilation(mask, iterations=1) & binary_dilation(~mask, iterations=1)


def compute_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    pred = pred.astype(bool)
    target = target.astype(bool)
    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    fn = np.logical_and(~pred, target).sum()
    tn = np.logical_and(~pred, ~target).sum()
    eps = 1e-8

    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)

    pred_skel = skeletonize(pred)
    target_skel = skeletonize(target)
    tprec = (np.logical_and(pred_skel, target).sum() + eps) / (pred_skel.sum() + eps)
    tsens = (np.logical_and(target_skel, pred).sum() + eps) / (target_skel.sum() + eps)
    cldice = (2 * tprec * tsens + eps) / (tprec + tsens + eps)

    pred_boundary = binary_boundary(pred)
    target_boundary = binary_boundary(target)
    pred_match = np.logical_and(binary_dilation(pred_boundary, iterations=2), target_boundary).sum()
    target_match = np.logical_and(binary_dilation(target_boundary, iterations=2), pred_boundary).sum()
    bprec = (pred_match + eps) / (pred_boundary.sum() + eps)
    brec = (target_match + eps) / (target_boundary.sum() + eps)
    boundary_f1 = (2 * bprec * brec + eps) / (bprec + brec + eps)
    fp_rate = (fp + eps) / (fp + tn + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "cldice": float(cldice),
        "boundary_f1": float(boundary_f1),
        "fp_rate": float(fp_rate),
    }


@torch.no_grad()
def collect_probs(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    model.eval()
    probs_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    for images, labels in loader:
        probs = torch.sigmoid(model(images.to(device))).cpu().numpy()
        for prob, target in zip(probs[:, 0], labels.numpy()[:, 0]):
            probs_all.append(prob)
            targets_all.append(target > 0)
    return probs_all, targets_all


def aggregate(probs: list[np.ndarray], targets: list[np.ndarray], threshold: float) -> dict[str, float]:
    totals: dict[str, list[float]] = {}
    for prob, target in zip(probs, targets):
        metrics = compute_metrics(prob >= threshold, target)
        for key, value in metrics.items():
            totals.setdefault(key, []).append(value)
    return {key: float(np.mean(values)) for key, values in totals.items()}


def create_model(arch: str, encoder_name: str) -> torch.nn.Module:
    kwargs = {
        "encoder_name": encoder_name,
        "encoder_weights": None,
        "in_channels": 3,
        "classes": 1,
    }
    if arch == "unet":
        return smp.Unet(**kwargs)
    if arch == "unetplusplus":
        return smp.UnetPlusPlus(**kwargs)
    if arch == "fpn":
        return smp.FPN(**kwargs)
    if arch == "deeplabv3plus":
        return smp.DeepLabV3Plus(**kwargs)
    if arch == "manet":
        return smp.MAnet(**kwargs)
    if arch == "linknet":
        return smp.Linknet(**kwargs)
    raise ValueError(f"Unsupported architecture: {arch}")


def parse_targets(values: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--target must be name=manifest, got: {value}")
        name, manifest = value.split("=", 1)
        if not name or not manifest:
            raise ValueError(f"--target must be name=manifest, got: {value}")
        parsed[name] = manifest
    return parsed


def main() -> None:
    args = parse_args()
    run_dir = resolve_project_path(args.run_dir, root=ROOT)
    config_path = run_dir / "run_config.json"
    best_path = run_dir / "best.pt"
    if not config_path.exists():
        raise FileNotFoundError(config_path)
    if not best_path.exists():
        raise FileNotFoundError(best_path)

    config = json.loads(config_path.read_text(encoding="utf-8"))
    arch = config.get("arch", "unet")
    encoder_name = config.get("encoder_name", "resnet18")
    source_manifest = config["source_manifest"]
    thresholds = [float(value) for value in args.thresholds.split(",") if value.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(arch=arch, encoder_name=encoder_name).to(device)
    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))

    source_records = load_manifest(source_manifest)
    val_records = filter_split(source_records, "val")
    if not val_records:
        raise RuntimeError(f"No source validation records for threshold calibration: {source_manifest}")
    val_loader = make_loader(val_records, args.image_size, args.batch_size, args.num_workers)
    val_probs, val_targets = collect_probs(model, val_loader, device)
    best_threshold, best_val = max(
        ((threshold, aggregate(val_probs, val_targets, threshold)) for threshold in thresholds),
        key=lambda item: item[1]["dice"],
    )

    rows: list[dict[str, str | int | float]] = []
    for target_name, target_manifest in parse_targets(args.target).items():
        records = load_manifest(target_manifest)
        test_records = filter_split(records, "test") or records
        loader = make_loader(test_records, args.image_size, args.batch_size, args.num_workers)
        probs, targets = collect_probs(model, loader, device)
        metrics = aggregate(probs, targets, best_threshold)
        rows.append(
            {
                "source": args.source,
                "method": args.method,
                "seed": args.seed,
                "target": target_name,
                "target_manifest": target_manifest,
                "threshold": best_threshold,
                "val_dice_at_threshold": best_val["dice"],
                "test_records": len(test_records),
                **metrics,
            }
        )

    out_csv = resolve_project_path(args.out_csv, root=ROOT) if args.out_csv else run_dir / "metrics_all_targets.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source",
        "method",
        "seed",
        "target",
        "target_manifest",
        "threshold",
        "val_dice_at_threshold",
        "test_records",
        "dice",
        "iou",
        "precision",
        "recall",
        "cldice",
        "boundary_f1",
        "fp_rate",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"out_csv": str(out_csv), "rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()


