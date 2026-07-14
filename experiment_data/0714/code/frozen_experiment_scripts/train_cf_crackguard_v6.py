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
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate project root.")


ROOT = _bootstrap_repo_root()

import numpy as np  # noqa: E402
from PIL import Image, ImageEnhance  # noqa: E402
from scipy.ndimage import binary_dilation  # noqa: E402
from skimage.filters import sobel  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
import segmentation_models_pytorch as smp  # noqa: E402

from tools.project.paths import resolve_project_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CF-CrackGuard V6: native-crack-aware, surface-constrained guard adaptation."
    )
    parser.add_argument("--source-manifest", default="database/canonical/manifests/cfd.jsonl")
    parser.add_argument("--target-manifest", default="")
    parser.add_argument("--synthetic-manifest", default="database/canonical/manifests/csf50k_full.jsonl")
    parser.add_argument("--synthetic-split", default="train")
    parser.add_argument("--cf-manifest", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--init-checkpoint", default="")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--real-repeat", type=int, default=50)
    parser.add_argument("--max-synthetic-samples", type=int, default=12000)
    parser.add_argument("--max-cf-samples", type=int, default=4000)
    parser.add_argument("--arch", choices=["unet", "unetplusplus", "fpn", "deeplabv3plus", "manet", "linknet"], default="unet")
    parser.add_argument("--encoder-name", default="resnet18")
    parser.add_argument("--encoder-weights", default="")
    parser.add_argument("--loss-mode", choices=["bce_dice", "bce_tversky", "focal_tversky"], default="bce_tversky")
    parser.add_argument("--pos-weight", type=float, default=1.15)
    parser.add_argument("--tversky-alpha", type=float, default=0.27)
    parser.add_argument("--tversky-beta", type=float, default=0.73)
    parser.add_argument("--tversky-gamma", type=float, default=0.75)
    parser.add_argument("--train-label-dilation", type=int, default=0)
    parser.add_argument("--seg-weight", type=float, default=1.0)
    parser.add_argument("--cf-pos-weight", type=float, default=0.75)
    parser.add_argument("--cf-neg-weight", type=float, default=0.35)
    parser.add_argument("--hard-neg-weight", type=float, default=1.5)
    parser.add_argument("--consistency-weight", type=float, default=0.20)
    parser.add_argument("--contrast-weight", type=float, default=0.15)
    parser.add_argument("--contrast-margin", type=float, default=0.25)
    parser.add_argument("--hard-edge-quantile", type=float, default=0.80)
    parser.add_argument("--hard-exclude-dilation", type=int, default=3)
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


def maybe_limit_records(records: list[dict], limit: int, seed: int) -> list[dict]:
    if limit <= 0 or len(records) <= limit:
        return records
    selected = list(records)
    random.Random(seed).shuffle(selected)
    return selected[:limit]


def maybe_augment_pair(
    image: Image.Image,
    label: Image.Image,
    augment: bool,
) -> tuple[Image.Image, Image.Image]:
    if not augment:
        return image, label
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
    return image, label


def maybe_augment_cf(
    positive: Image.Image,
    negative: Image.Image,
    label: Image.Image,
    valid: Image.Image,
    support: Image.Image,
    augment: bool,
) -> tuple[Image.Image, Image.Image, Image.Image, Image.Image, Image.Image]:
    if not augment:
        return positive, negative, label, valid, support
    if random.random() < 0.5:
        positive = positive.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        negative = negative.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        label = label.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        valid = valid.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        support = support.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if random.random() < 0.5:
        positive = positive.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        negative = negative.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        label = label.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        valid = valid.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        support = support.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if random.random() < 0.5:
        factor = random.uniform(0.75, 1.25)
        positive = ImageEnhance.Brightness(positive).enhance(factor)
        negative = ImageEnhance.Brightness(negative).enhance(factor)
    if random.random() < 0.5:
        factor = random.uniform(0.75, 1.25)
        positive = ImageEnhance.Contrast(positive).enhance(factor)
        negative = ImageEnhance.Contrast(negative).enhance(factor)
    return positive, negative, label, valid, support


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


def label_to_tensor(label: Image.Image, dilation: int) -> torch.Tensor:
    array = (np.asarray(label) > 0).astype(np.float32)
    if dilation > 0:
        array = binary_dilation(array.astype(bool), iterations=dilation).astype(np.float32)
    return torch.from_numpy(array)[None, ...]


def make_hard_bg_mask(
    image_gray: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    hard_edge_quantile: float,
    exclude_dilation: int,
) -> np.ndarray:
    target_bool = target.astype(bool)
    excluded = binary_dilation(target_bool, iterations=max(0, exclude_dilation)) if exclude_dilation > 0 else target_bool
    bg = (~excluded) & valid.astype(bool)
    if int(bg.sum()) == 0:
        return np.zeros_like(target_bool, dtype=np.float32)
    edge = sobel(image_gray.astype(np.float32))
    values = edge[bg]
    if values.size == 0:
        return np.zeros_like(target_bool, dtype=np.float32)
    threshold = float(np.quantile(values, hard_edge_quantile))
    hard = bg & (edge >= threshold)
    return hard.astype(np.float32)


class CrackDataset(Dataset):
    def __init__(self, records: list[dict], image_size: int, augment: bool, label_dilation: int) -> None:
        self.records = records
        self.image_size = image_size
        self.augment = augment
        self.label_dilation = max(0, label_dilation)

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
        image, label = maybe_augment_pair(image, label, self.augment)
        return image_to_tensor(image), label_to_tensor(label, self.label_dilation)


class CounterfactualDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        image_size: int,
        augment: bool,
        label_dilation: int,
        hard_edge_quantile: float,
        hard_exclude_dilation: int,
    ) -> None:
        self.records = records
        self.image_size = image_size
        self.augment = augment
        self.label_dilation = max(0, label_dilation)
        self.hard_edge_quantile = hard_edge_quantile
        self.hard_exclude_dilation = hard_exclude_dilation

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        record = self.records[index]
        positive = Image.open(resolve_project_path(record["image"], root=ROOT)).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        negative = Image.open(resolve_project_path(record["negative_image"], root=ROOT)).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        label = Image.open(resolve_project_path(record["label"], root=ROOT)).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        valid = Image.open(resolve_project_path(record["valid_mask"], root=ROOT)).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        support = Image.open(resolve_project_path(record["support_mask"], root=ROOT)).convert("L").resize(
            (self.image_size, self.image_size), Image.Resampling.NEAREST
        )
        positive, negative, label, valid, support = maybe_augment_cf(
            positive, negative, label, valid, support, self.augment
        )
        label_array = (np.asarray(label) > 0).astype(np.float32)
        valid_array = (np.asarray(valid) > 0).astype(np.float32)
        support_array = (np.asarray(support) > 0).astype(np.float32)
        if self.label_dilation > 0:
            label_array = binary_dilation(label_array.astype(bool), iterations=self.label_dilation).astype(np.float32)
        positive_valid = np.maximum(valid_array, label_array)
        gray = np.asarray(negative.convert("L"), dtype=np.float32) / 255.0
        hard_bg = make_hard_bg_mask(
            image_gray=gray,
            target=label_array,
            valid=valid_array,
            hard_edge_quantile=self.hard_edge_quantile,
            exclude_dilation=self.hard_exclude_dilation,
        )
        return (
            image_to_tensor(positive),
            torch.from_numpy(label_array)[None, ...],
            image_to_tensor(negative),
            torch.from_numpy(hard_bg)[None, ...],
            torch.from_numpy(valid_array)[None, ...],
            torch.from_numpy(positive_valid)[None, ...],
            torch.from_numpy(support_array)[None, ...],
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


def masked_segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    loss_mode: str,
    pos_weight: float,
    alpha: float,
    beta: float,
    gamma: float,
    eps: float = 1e-6,
) -> torch.Tensor:
    valid = torch.clamp(valid, 0.0, 1.0)
    positive_weight = torch.tensor([pos_weight], device=logits.device)
    bce_map = torch.nn.functional.binary_cross_entropy_with_logits(
        logits, target, pos_weight=positive_weight, reduction="none"
    )
    bce_value = torch.sum(bce_map * valid) / torch.clamp(valid.sum(), min=1.0)
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)
    tp = torch.sum(probs * target * valid, dim=dims)
    fp = torch.sum(probs * (1.0 - target) * valid, dim=dims)
    fn = torch.sum((1.0 - probs) * target * valid, dim=dims)
    if loss_mode == "bce_dice":
        denominator = 2.0 * tp + fp + fn
        region_loss = 1.0 - ((2.0 * tp + eps) / (denominator + eps))
    else:
        region_loss = 1.0 - ((tp + eps) / (tp + alpha * fp + beta * fn + eps))
        if loss_mode == "focal_tversky":
            region_loss = torch.pow(region_loss, gamma)
    return bce_value + region_loss.mean() if loss_mode != "focal_tversky" else region_loss.mean()


def weighted_zero_bce(
    logits: torch.Tensor,
    hard_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    hard_weight: float,
) -> torch.Tensor:
    weights = valid_mask * (1.0 + hard_weight * hard_mask)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(
        logits,
        torch.zeros_like(logits),
        weight=weights,
        reduction="sum",
    )
    return loss / torch.clamp(weights.sum(), min=1.0)


def infinite_batches(loader: DataLoader):
    """Repeat a loader without itertools.cycle retaining every image batch in RAM."""
    while True:
        yield from loader


def train_one_epoch(
    model: torch.nn.Module,
    seg_loader: DataLoader,
    cf_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args: argparse.Namespace,
) -> dict[str, float]:
    model.train()
    pos_bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([args.pos_weight], device=device))
    cf_iter = infinite_batches(cf_loader)
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    losses: dict[str, list[float]] = {
        "total": [],
        "seg": [],
        "cf_pos": [],
        "cf_neg": [],
        "consistency": [],
        "contrast": [],
    }
    for seg_images, seg_labels in seg_loader:
        pos_images, cf_labels, neg_images, hard_masks, valid_masks, pos_valid_masks, support_masks = next(cf_iter)
        seg_images = seg_images.to(device)
        seg_labels = seg_labels.to(device)
        pos_images = pos_images.to(device)
        cf_labels = cf_labels.to(device)
        neg_images = neg_images.to(device)
        hard_masks = hard_masks.to(device)
        valid_masks = valid_masks.to(device)
        pos_valid_masks = pos_valid_masks.to(device)
        support_masks = support_masks.to(device)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            seg_logits = model(seg_images)
            pos_logits = model(pos_images)
            neg_logits = model(neg_images)

            seg_loss = segmentation_loss(
                seg_logits,
                seg_labels,
                bce=pos_bce,
                loss_mode=args.loss_mode,
                alpha=args.tversky_alpha,
                beta=args.tversky_beta,
                gamma=args.tversky_gamma,
            )
            cf_pos_loss = masked_segmentation_loss(
                pos_logits,
                cf_labels,
                valid=pos_valid_masks,
                loss_mode=args.loss_mode,
                pos_weight=args.pos_weight,
                alpha=args.tversky_alpha,
                beta=args.tversky_beta,
                gamma=args.tversky_gamma,
            )
            cf_neg_loss = weighted_zero_bce(
                neg_logits, hard_masks, valid_masks, hard_weight=args.hard_neg_weight
            )

            outside = valid_masks * (1.0 - support_masks)
            pos_prob = torch.sigmoid(pos_logits)
            neg_prob = torch.sigmoid(neg_logits)
            consistency_loss = torch.sum(torch.abs(pos_prob - neg_prob) * outside) / (torch.sum(outside) + 1e-6)
            inside = torch.clamp(cf_labels, min=0.0, max=1.0)
            contrast_gap = pos_prob - neg_prob
            contrast_loss = torch.sum(torch.relu(args.contrast_margin - contrast_gap) * inside) / (torch.sum(inside) + 1e-6)

            loss = (
                args.seg_weight * seg_loss
                + args.cf_pos_weight * cf_pos_loss
                + args.cf_neg_weight * cf_neg_loss
                + args.consistency_weight * consistency_loss
                + args.contrast_weight * contrast_loss
            )
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        losses["total"].append(float(loss.detach().cpu()))
        losses["seg"].append(float(seg_loss.detach().cpu()))
        losses["cf_pos"].append(float(cf_pos_loss.detach().cpu()))
        losses["cf_neg"].append(float(cf_neg_loss.detach().cpu()))
        losses["consistency"].append(float(consistency_loss.detach().cpu()))
        losses["contrast"].append(float(contrast_loss.detach().cpu()))
    return {key: float(np.mean(values)) if values else 0.0 for key, values in losses.items()}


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
    return {
        "dice": float((2 * tp + eps) / (2 * tp + fp + fn + eps)),
        "iou": float((tp + eps) / (tp + fp + fn + eps)),
        "precision": float((tp + eps) / (tp + fp + eps)),
        "recall": float((tp + eps) / (tp + fn + eps)),
        "cldice": float(cldice),
        "boundary_f1": float((2 * bprec * brec + eps) / (bprec + brec + eps)),
        "fp_rate": float((fp + eps) / (fp + tn + eps)),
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


def make_crack_loader(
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
        drop_last=augment,
    )


def make_cf_loader(
    records: list[dict],
    image_size: int,
    batch_size: int,
    augment: bool,
    workers: int,
    label_dilation: int,
    hard_edge_quantile: float,
    hard_exclude_dilation: int,
) -> DataLoader:
    return DataLoader(
        CounterfactualDataset(
            records,
            image_size=image_size,
            augment=augment,
            label_dilation=label_dilation,
            hard_edge_quantile=hard_edge_quantile,
            hard_exclude_dilation=hard_exclude_dilation,
        ),
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    out_dir = resolve_project_path(args.out_dir, root=ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)

    source_records = load_manifest(args.source_manifest)
    source_train = filter_split(source_records, "train")
    source_val = filter_split(source_records, "val")
    source_test = filter_split(source_records, "test")
    synthetic_train: list[dict] = []
    if args.synthetic_manifest:
        synthetic_records = load_manifest(args.synthetic_manifest)
        synthetic_train = filter_split(synthetic_records, args.synthetic_split) or synthetic_records
        synthetic_train = maybe_limit_records(synthetic_train, args.max_synthetic_samples, args.seed)
    cf_records = filter_split(load_manifest(args.cf_manifest), "train")
    cf_records = maybe_limit_records(cf_records, args.max_cf_samples, args.seed)
    train_records = source_train * max(1, args.real_repeat) + synthetic_train
    if not train_records:
        raise RuntimeError("No segmentation training records.")
    if not cf_records:
        raise RuntimeError("No counterfactual training records.")

    target_test_records: list[dict] = []
    if args.target_manifest:
        target_records = load_manifest(args.target_manifest)
        target_test_records = filter_split(target_records, "test") or target_records

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(args.arch, args.encoder_name, args.encoder_weights).to(device)
    if args.init_checkpoint:
        init_path = resolve_project_path(args.init_checkpoint, root=ROOT)
        state = torch.load(init_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    seg_loader = make_crack_loader(
        train_records,
        image_size=args.image_size,
        batch_size=args.batch_size,
        augment=args.augment,
        workers=args.num_workers,
        label_dilation=args.train_label_dilation,
    )
    cf_loader = make_cf_loader(
        cf_records,
        image_size=args.image_size,
        batch_size=args.batch_size,
        augment=args.augment,
        workers=args.num_workers,
        label_dilation=args.train_label_dilation,
        hard_edge_quantile=args.hard_edge_quantile,
        hard_exclude_dilation=args.hard_exclude_dilation,
    )
    val_loader = make_crack_loader(source_val, args.image_size, args.batch_size, False, args.num_workers, 0)
    source_test_loader = make_crack_loader(source_test, args.image_size, args.batch_size, False, args.num_workers, 0)
    target_test_loader = (
        make_crack_loader(target_test_records, args.image_size, args.batch_size, False, args.num_workers, 0)
        if target_test_records
        else None
    )

    best_val = -1.0
    best_path = out_dir / "best.pt"
    history: list[dict[str, float | int]] = []
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_one_epoch(model, seg_loader, cf_loader, optimizer, device, args)
        val_metrics = evaluate(model, val_loader, device) if source_val else {"dice": 0.0}
        row = {
            "epoch": epoch,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        if val_metrics.get("dice", 0.0) > best_val:
            best_val = val_metrics.get("dice", 0.0)
            torch.save(model.state_dict(), best_path)
        print(
            f"epoch={epoch} train_total={train_metrics['total']:.4f} "
            f"train_neg={train_metrics['cf_neg']:.4f} val_dice={val_metrics.get('dice', 0.0):.4f}",
            flush=True,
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
                **vars(args),
                "source_train_records": len(source_train),
                "synthetic_train_records": len(synthetic_train),
                "cf_train_records": len(cf_records),
                "total_seg_train_records": len(train_records),
                "source_val_records": len(source_val),
                "source_test_records": len(source_test),
                "target_test_records": len(target_test_records),
                "device": str(device),
                "method_family": "CF-CrackGuard-native-safe-v6",
                "loader_protocol": "streaming repeat with native-crack ignore and intervention support masks",
                "counterfactual_validity_protocol": {
                    "negative_loss": "valid target-surface pixels only",
                    "positive_loss": "injected crack plus valid non-crack pixels; native suspected cracks ignored",
                    "consistency": "valid pixels outside intervention support only",
                },
            },
            handle,
            indent=2,
        )
    print(json.dumps({"out_dir": str(out_dir), "results": results}, indent=2), flush=True)


if __name__ == "__main__":
    main()
