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
from PIL import Image, ImageEnhance  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402

from cf_cracksynth.utils.paths import resolve_project_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal U-Net baseline on canonical manifests.")
    parser.add_argument("--source-manifest", default="database/canonical/manifests/cfd.jsonl")
    parser.add_argument("--target-manifest", default="")
    parser.add_argument("--synthetic-manifest", default="")
    parser.add_argument("--synthetic-split", default="train")
    parser.add_argument("--max-synthetic-samples", type=int, default=0)
    parser.add_argument("--real-repeat", type=int, default=1)
    parser.add_argument("--out-dir", default="runs/baselines/real_only_smoke")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument(
        "--arch",
        choices=["unet", "unetplusplus", "fpn", "deeplabv3plus", "manet", "linknet"],
        default="unet",
    )
    parser.add_argument("--encoder-name", default="resnet18")
    parser.add_argument("--encoder-weights", default="")
    parser.add_argument("--loss-mode", choices=["bce_dice", "bce_tversky", "focal_tversky"], default="bce_dice")
    parser.add_argument("--pos-weight", type=float, default=1.0)
    parser.add_argument("--tversky-alpha", type=float, default=0.3)
    parser.add_argument("--tversky-beta", type=float, default=0.7)
    parser.add_argument("--tversky-gamma", type=float, default=0.75)
    parser.add_argument("--train-label-dilation", type=int, default=0)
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
    return [record for record in records if record["split"] == split]


def maybe_limit_records(records: list[dict], limit: int, seed: int) -> list[dict]:
    if limit <= 0 or len(records) <= limit:
        return records
    selected = list(records)
    random.Random(seed).shuffle(selected)
    return selected[:limit]


class CrackDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        image_size: int,
        augment: bool = False,
        label_dilation: int = 0,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.augment = augment
        self.label_dilation = max(0, label_dilation)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        record = self.records[index]
        image_path = resolve_project_path(record["image"], root=ROOT)
        label_path = resolve_project_path(record["label"], root=ROOT)

        image = Image.open(image_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        label = Image.open(label_path).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )

        if self.augment:
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                label = label.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                label = label.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(image).enhance(random.uniform(0.75, 1.25))
            if random.random() < 0.5:
                image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        label_array = (np.asarray(label) > 0).astype(np.float32)
        if self.label_dilation > 0:
            label_array = binary_dilation(label_array.astype(bool), iterations=self.label_dilation).astype(np.float32)

        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        label_tensor = torch.from_numpy(label_array)[None, ...]
        return image_tensor, label_tensor


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    intersection = torch.sum(probs * target, dim=dims)
    denominator = torch.sum(probs + target, dim=dims)
    dice = (2 * intersection + eps) / (denominator + eps)
    return 1 - dice.mean()


def tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float,
    beta: float,
    gamma: float = 1.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    tp = torch.sum(probs * target, dim=dims)
    fp = torch.sum(probs * (1.0 - target), dim=dims)
    fn = torch.sum((1.0 - probs) * target, dim=dims)
    score = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    loss = 1.0 - score
    if gamma != 1.0:
        loss = torch.pow(loss, gamma)
    return loss.mean()


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    bce: torch.nn.Module,
    loss_mode: str,
    alpha: float,
    beta: float,
    gamma: float,
) -> torch.Tensor:
    if loss_mode == "bce_dice":
        return bce(logits, target) + dice_loss(logits, target)
    if loss_mode == "bce_tversky":
        return bce(logits, target) + tversky_loss(logits, target, alpha=alpha, beta=beta)
    return tversky_loss(logits, target, alpha=alpha, beta=beta, gamma=gamma)


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_mode: str,
    pos_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
    tversky_gamma: float,
) -> float:
    model.train()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    losses: list[float] = []
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = segmentation_loss(
            logits,
            labels,
            bce=bce,
            loss_mode=loss_mode,
            alpha=tversky_alpha,
            beta=tversky_beta,
            gamma=tversky_gamma,
        )
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    dilated = binary_dilation(mask, iterations=1)
    eroded_background = binary_dilation(~mask, iterations=1)
    return dilated & eroded_background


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
def evaluate(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    totals: dict[str, list[float]] = {}
    for images, labels in loader:
        images = images.to(device)
        logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        targets = labels.numpy()
        for pred, target in zip(probs[:, 0] >= 0.5, targets[:, 0] > 0):
            metrics = compute_metrics(pred, target)
            for key, value in metrics.items():
                totals.setdefault(key, []).append(value)
    return {key: float(np.mean(values)) for key, values in totals.items()}


def make_loader(
    records: list[dict],
    image_size: int,
    batch_size: int,
    augment: bool,
    workers: int,
    label_dilation: int = 0,
) -> DataLoader:
    return DataLoader(
        CrackDataset(records, image_size=image_size, augment=augment, label_dilation=label_dilation),
        batch_size=batch_size,
        shuffle=augment,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def create_model(arch: str, encoder_name: str, encoder_weights: str | None) -> torch.nn.Module:
    kwargs = {
        "encoder_name": encoder_name,
        "encoder_weights": encoder_weights or None,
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


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = resolve_project_path(args.out_dir, root=ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_records = load_manifest(args.source_manifest)
    source_train_records = filter_split(source_records, "train")
    train_records = source_train_records * max(1, args.real_repeat)
    val_records = filter_split(source_records, "val")
    source_test_records = filter_split(source_records, "test")
    if not train_records:
        raise RuntimeError("No source train records found.")

    synthetic_train_records: list[dict] = []
    if args.synthetic_manifest:
        synthetic_records = load_manifest(args.synthetic_manifest)
        synthetic_train_records = filter_split(synthetic_records, args.synthetic_split) or synthetic_records
        synthetic_train_records = maybe_limit_records(
            synthetic_train_records,
            limit=args.max_synthetic_samples,
            seed=args.seed,
        )
        train_records = train_records + synthetic_train_records

    target_test_records: list[dict] = []
    if args.target_manifest:
        target_records = load_manifest(args.target_manifest)
        target_test_records = filter_split(target_records, "test") or target_records

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(args.arch, args.encoder_name, args.encoder_weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    train_loader = make_loader(
        train_records,
        args.image_size,
        args.batch_size,
        augment=args.augment,
        workers=args.num_workers,
        label_dilation=args.train_label_dilation,
    )
    val_loader = make_loader(
        val_records, args.image_size, args.batch_size, augment=False, workers=args.num_workers
    )
    source_test_loader = make_loader(
        source_test_records, args.image_size, args.batch_size, augment=False, workers=args.num_workers
    )
    target_test_loader = (
        make_loader(target_test_records, args.image_size, args.batch_size, augment=False, workers=args.num_workers)
        if target_test_records
        else None
    )

    history: list[dict[str, float | int]] = []
    best_val = -1.0
    best_path = out_dir / "best.pt"
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            loss_mode=args.loss_mode,
            pos_weight=args.pos_weight,
            tversky_alpha=args.tversky_alpha,
            tversky_beta=args.tversky_beta,
            tversky_gamma=args.tversky_gamma,
        )
        val_metrics = evaluate(model, val_loader, device) if val_records else {"dice": 0.0}
        row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        if val_metrics.get("dice", 0.0) > best_val:
            best_val = val_metrics.get("dice", 0.0)
            torch.save(model.state_dict(), best_path)
        print(f"epoch={epoch} train_loss={train_loss:.4f} val_dice={val_metrics.get('dice', 0):.4f}")

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    results = []
    source_metrics = evaluate(model, source_test_loader, device)
    results.append({"dataset": "source_test", "split": "test", **source_metrics})
    if target_test_loader is not None:
        target_metrics = evaluate(model, target_test_loader, device)
        results.append({"dataset": "target_test", "split": "test", **target_metrics})

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in history for key in row}))
        writer.writeheader()
        writer.writerows(history)

    with (out_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_manifest": args.source_manifest,
                "target_manifest": args.target_manifest,
                "synthetic_manifest": args.synthetic_manifest,
                "synthetic_split": args.synthetic_split,
                "max_synthetic_samples": args.max_synthetic_samples,
                "real_repeat": args.real_repeat,
                "source_train_records": len(source_train_records),
                "synthetic_train_records": len(synthetic_train_records),
                "total_train_records": len(train_records),
                "source_val_records": len(val_records),
                "source_test_records": len(source_test_records),
                "target_test_records": len(target_test_records),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "image_size": args.image_size,
                "lr": args.lr,
                "seed": args.seed,
                "augment": args.augment,
                "arch": args.arch,
                "encoder_name": args.encoder_name,
                "encoder_weights": args.encoder_weights,
                "loss_mode": args.loss_mode,
                "pos_weight": args.pos_weight,
                "tversky_alpha": args.tversky_alpha,
                "tversky_beta": args.tversky_beta,
                "tversky_gamma": args.tversky_gamma,
                "train_label_dilation": args.train_label_dilation,
            },
            handle,
            indent=2,
        )

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in results for key in row}))
        writer.writeheader()
        writer.writerows(results)

    print(json.dumps({"out_dir": str(out_dir), "results": results}, indent=2))


if __name__ == "__main__":
    main()


