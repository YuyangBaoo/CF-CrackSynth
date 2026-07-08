from __future__ import annotations

import argparse
import csv
import json
import random
from itertools import cycle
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
    parser = argparse.ArgumentParser(description="Train U-Net with counterfactual crack pairs.")
    parser.add_argument("--source-manifest", default="database/canonical/manifests/cfd.jsonl")
    parser.add_argument("--target-manifest", default="database/canonical/manifests/s2ds_crack_crackonly.jsonl")
    parser.add_argument("--cf-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--neg-weight", type=float, default=0.0)
    parser.add_argument("--consistency-weight", type=float, default=0.0)
    parser.add_argument("--max-cf-samples", type=int, default=0)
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


def load_image_label(
    record: dict,
    image_size: int,
    augment: bool,
    label_dilation: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    image = Image.open(resolve_project_path(record["image"], root=ROOT)).convert("RGB").resize(
        (image_size, image_size), Image.Resampling.BILINEAR
    )
    label = Image.open(resolve_project_path(record["label"], root=ROOT)).convert("L").resize(
        (image_size, image_size), Image.Resampling.NEAREST
    )

    if augment:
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
    if label_dilation > 0:
        label_array = binary_dilation(label_array.astype(bool), iterations=label_dilation).astype(np.float32)
    return torch.from_numpy(image_array).permute(2, 0, 1), torch.from_numpy(label_array)[None, ...]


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
        return load_image_label(
            self.records[index],
            image_size=self.image_size,
            augment=self.augment,
            label_dilation=self.label_dilation,
        )


class CounterfactualDataset(Dataset):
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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        record = self.records[index]
        positive_image = Image.open(resolve_project_path(record["image"], root=ROOT)).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        negative = Image.open(resolve_project_path(record["negative_image"], root=ROOT)).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        label_image = Image.open(resolve_project_path(record["label"], root=ROOT)).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        if self.augment:
            if random.random() < 0.5:
                positive_image = positive_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                negative = negative.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                label_image = label_image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if random.random() < 0.5:
                positive_image = positive_image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                negative = negative.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
                label_image = label_image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            if random.random() < 0.5:
                factor = random.uniform(0.75, 1.25)
                positive_image = ImageEnhance.Brightness(positive_image).enhance(factor)
                negative = ImageEnhance.Brightness(negative).enhance(factor)
            if random.random() < 0.5:
                factor = random.uniform(0.75, 1.25)
                positive_image = ImageEnhance.Contrast(positive_image).enhance(factor)
                negative = ImageEnhance.Contrast(negative).enhance(factor)
        positive_array = np.asarray(positive_image, dtype=np.float32) / 255.0
        label_array = (np.asarray(label_image) > 0).astype(np.float32)
        if self.label_dilation > 0:
            label_array = binary_dilation(label_array.astype(bool), iterations=self.label_dilation).astype(np.float32)
        negative_array = np.asarray(negative, dtype=np.float32) / 255.0
        positive = torch.from_numpy(positive_array).permute(2, 0, 1)
        label = torch.from_numpy(label_array)[None, ...]
        negative_tensor = torch.from_numpy(negative_array).permute(2, 0, 1)
        return positive, label, negative_tensor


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
        logits = model(images.to(device))
        probs = torch.sigmoid(logits).cpu().numpy()
        targets = labels.numpy()
        for pred, target in zip(probs[:, 0] >= 0.5, targets[:, 0] > 0):
            metrics = compute_metrics(pred, target)
            for key, value in metrics.items():
                totals.setdefault(key, []).append(value)
    return {key: float(np.mean(values)) for key, values in totals.items()}


def make_loader(records: list[dict], image_size: int, batch_size: int, augment: bool, workers: int) -> DataLoader:
    return DataLoader(
        CrackDataset(records, image_size=image_size, augment=augment),
        batch_size=batch_size,
        shuffle=augment,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_train_loader(
    records: list[dict],
    image_size: int,
    batch_size: int,
    augment: bool,
    workers: int,
    label_dilation: int,
) -> DataLoader:
    return DataLoader(
        CrackDataset(records, image_size=image_size, augment=augment, label_dilation=label_dilation),
        batch_size=batch_size,
        shuffle=augment,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def make_cf_loader(
    records: list[dict],
    image_size: int,
    batch_size: int,
    augment: bool,
    workers: int,
    label_dilation: int = 0,
) -> DataLoader:
    return DataLoader(
        CounterfactualDataset(
            records,
            image_size=image_size,
            augment=augment,
            label_dilation=label_dilation,
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
    )


def train_one_epoch(
    model: torch.nn.Module,
    real_loader: DataLoader,
    cf_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    neg_weight: float,
    consistency_weight: float,
    loss_mode: str,
    pos_weight: float,
    tversky_alpha: float,
    tversky_beta: float,
    tversky_gamma: float,
) -> dict[str, float]:
    model.train()
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
    neg_bce = torch.nn.BCEWithLogitsLoss()
    real_iter = cycle(real_loader)
    losses: dict[str, list[float]] = {"total": [], "real": [], "cf_pos": [], "cf_neg": [], "cf_consistency": []}

    for pos_images, labels, neg_images in cf_loader:
        real_images, real_labels = next(real_iter)
        real_images = real_images.to(device)
        real_labels = real_labels.to(device)
        pos_images = pos_images.to(device)
        labels = labels.to(device)
        neg_images = neg_images.to(device)

        optimizer.zero_grad(set_to_none=True)

        real_logits = model(real_images)
        pos_logits = model(pos_images)
        real_loss = segmentation_loss(
            real_logits,
            real_labels,
            bce=bce,
            loss_mode=loss_mode,
            alpha=tversky_alpha,
            beta=tversky_beta,
            gamma=tversky_gamma,
        )
        pos_loss = segmentation_loss(
            pos_logits,
            labels,
            bce=bce,
            loss_mode=loss_mode,
            alpha=tversky_alpha,
            beta=tversky_beta,
            gamma=tversky_gamma,
        )

        neg_loss = torch.tensor(0.0, device=device)
        consistency_loss = torch.tensor(0.0, device=device)
        if neg_weight > 0 or consistency_weight > 0:
            neg_logits = model(neg_images)
            if neg_weight > 0:
                neg_loss = neg_bce(neg_logits, torch.zeros_like(labels))
            if consistency_weight > 0:
                outside = 1.0 - labels
                pos_probs = torch.sigmoid(pos_logits)
                neg_probs = torch.sigmoid(neg_logits)
                consistency_loss = torch.sum(torch.abs(pos_probs - neg_probs) * outside) / (torch.sum(outside) + 1e-6)

        loss = real_loss + pos_loss + neg_weight * neg_loss + consistency_weight * consistency_loss
        loss.backward()
        optimizer.step()

        losses["total"].append(float(loss.detach().cpu()))
        losses["real"].append(float(real_loss.detach().cpu()))
        losses["cf_pos"].append(float(pos_loss.detach().cpu()))
        losses["cf_neg"].append(float(neg_loss.detach().cpu()))
        losses["cf_consistency"].append(float(consistency_loss.detach().cpu()))

    return {key: float(np.mean(values)) if values else 0.0 for key, values in losses.items()}


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = resolve_project_path(args.out_dir, root=ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_records = load_manifest(args.source_manifest)
    train_records = filter_split(source_records, "train")
    val_records = filter_split(source_records, "val")
    source_test_records = filter_split(source_records, "test")
    cf_records = filter_split(load_manifest(args.cf_manifest), "train")
    cf_records = maybe_limit_records(cf_records, args.max_cf_samples, args.seed)
    if not train_records:
        raise RuntimeError("No source train records found.")
    if not cf_records:
        raise RuntimeError("No counterfactual train records found.")

    target_test_records: list[dict] = []
    if args.target_manifest:
        target_records = load_manifest(args.target_manifest)
        target_test_records = filter_split(target_records, "test") or target_records

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=args.encoder_weights or None,
        in_channels=3,
        classes=1,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    real_loader = make_train_loader(
        train_records,
        args.image_size,
        args.batch_size,
        augment=args.augment,
        workers=args.num_workers,
        label_dilation=args.train_label_dilation,
    )
    cf_loader = make_cf_loader(
        cf_records,
        args.image_size,
        args.batch_size,
        augment=args.augment,
        workers=args.num_workers,
        label_dilation=args.train_label_dilation,
    )
    val_loader = make_loader(val_records, args.image_size, args.batch_size, augment=False, workers=args.num_workers)
    source_test_loader = make_loader(source_test_records, args.image_size, args.batch_size, augment=False, workers=args.num_workers)
    target_test_loader = make_loader(target_test_records, args.image_size, args.batch_size, augment=False, workers=args.num_workers) if target_test_records else None

    best_val = -1.0
    best_path = out_dir / "best.pt"
    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(
            model,
            real_loader=real_loader,
            cf_loader=cf_loader,
            optimizer=optimizer,
            device=device,
            neg_weight=args.neg_weight,
            consistency_weight=args.consistency_weight,
            loss_mode=args.loss_mode,
            pos_weight=args.pos_weight,
            tversky_alpha=args.tversky_alpha,
            tversky_beta=args.tversky_beta,
            tversky_gamma=args.tversky_gamma,
        )
        val_metrics = evaluate(model, val_loader, device) if val_records else {"dice": 0.0}
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        if val_metrics.get("dice", 0.0) > best_val:
            best_val = val_metrics.get("dice", 0.0)
            torch.save(model.state_dict(), best_path)
        print(
            f"epoch={epoch} train_total={train_metrics['total']:.4f} "
            f"val_dice={val_metrics.get('dice', 0):.4f}"
        )

    model.load_state_dict(torch.load(best_path, map_location=device, weights_only=True))
    results = [{"dataset": "source_test", "split": "test", **evaluate(model, source_test_loader, device)}]
    if target_test_loader is not None:
        results.append({"dataset": "target_test", "split": "test", **evaluate(model, target_test_loader, device)})

    with (out_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in history for key in row}))
        writer.writeheader()
        writer.writerows(history)

    with (out_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in results for key in row}))
        writer.writeheader()
        writer.writerows(results)

    with (out_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "source_manifest": args.source_manifest,
                "target_manifest": args.target_manifest,
                "cf_manifest": args.cf_manifest,
                "source_train_records": len(train_records),
                "cf_train_records": len(cf_records),
                "max_cf_samples": args.max_cf_samples,
                "source_val_records": len(val_records),
                "source_test_records": len(source_test_records),
                "target_test_records": len(target_test_records),
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "image_size": args.image_size,
                "lr": args.lr,
                "seed": args.seed,
                "augment": args.augment,
                "neg_weight": args.neg_weight,
                "consistency_weight": args.consistency_weight,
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

    print(json.dumps({"out_dir": str(out_dir), "results": results}, indent=2))


if __name__ == "__main__":
    main()


