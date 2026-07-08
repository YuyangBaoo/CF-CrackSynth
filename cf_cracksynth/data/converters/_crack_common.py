from __future__ import annotations

import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image

from cf_cracksynth.utils.paths import resolve_project_path, to_project_relative


IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
DEFAULT_LABEL_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
SPLIT_ORDER = ("train", "val", "test")


@dataclass(frozen=True)
class Pair:
    image: Path
    label: Path
    split: str
    sample_key: str


def find_first_existing(base: Path, candidates: Iterable[str]) -> Path:
    for candidate in candidates:
        path = base / candidate
        if path.exists():
            return path
    tried = ", ".join(str(base / candidate) for candidate in candidates)
    raise FileNotFoundError(f"None of the candidate directories exists: {tried}")


def iter_files(directory: Path, extensions: Iterable[str]) -> list[Path]:
    allowed = {extension.lower() for extension in extensions}
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in allowed
    )


def iter_images(directory: Path) -> list[Path]:
    return iter_files(directory, IMAGE_EXTENSIONS)


def normalize_stem(path: Path) -> str:
    stem = path.stem.lower()
    for suffix in ("_mask", "-mask", "_label", "-label", "_gt", "-gt", "_groundtruth"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def pair_files(
    image_dir: Path,
    label_dir: Path,
    label_extensions: Iterable[str] = DEFAULT_LABEL_EXTENSIONS,
) -> list[tuple[Path, Path, str]]:
    images = iter_images(image_dir)
    labels = iter_files(label_dir, label_extensions)
    labels_by_key = {normalize_stem(label): label for label in labels}
    pairs: list[tuple[Path, Path, str]] = []

    for image in images:
        key = normalize_stem(image)
        label = labels_by_key.get(key)
        if label is not None:
            pairs.append((image, label, key))

    if not pairs:
        raise FileNotFoundError(
            f"No image-label pairs found. image_dir={image_dir}, label_dir={label_dir}"
        )
    return pairs


def split_pairs(
    pairs: list[tuple[Path, Path, str]],
    ratios: dict,
    seed: int,
) -> list[Pair]:
    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)

    train_ratio = float(ratios.get("train", 0.7))
    val_ratio = float(ratios.get("val", 0.1))
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    split_items = {
        "train": shuffled[:n_train],
        "val": shuffled[n_train : n_train + n_val],
        "test": shuffled[n_train + n_val :],
    }
    return [
        Pair(image=image, label=label, split=split, sample_key=key)
        for split, items in split_items.items()
        for image, label, key in items
    ]


def collect_pairs(raw_dir: Path, layout: dict, seed: int) -> list[Pair]:
    layout_type = layout.get("type", "paired_dirs")
    image_dirs = layout.get("image_dirs", ["images", "image"])
    label_dirs = layout.get("label_dirs", ["masks", "labels", "groundTruth"])
    label_extensions = layout.get("label_extensions", DEFAULT_LABEL_EXTENSIONS)

    if layout_type == "split_dirs":
        pairs: list[Pair] = []
        split_names = layout.get("split_names", {split: split for split in SPLIT_ORDER})
        for split in SPLIT_ORDER:
            split_dir = raw_dir / split_names.get(split, split)
            image_dir = find_first_existing(split_dir, image_dirs)
            label_dir = find_first_existing(split_dir, label_dirs)
            for image, label, key in pair_files(image_dir, label_dir, label_extensions):
                pairs.append(Pair(image=image, label=label, split=split, sample_key=key))
        return pairs

    if layout_type == "paired_dirs":
        image_dir = find_first_existing(raw_dir, image_dirs)
        label_dir = find_first_existing(raw_dir, label_dirs)
        ratios = layout.get("split_ratios", {"train": 0.7, "val": 0.1, "test": 0.2})
        return split_pairs(
            pair_files(image_dir, label_dir, label_extensions),
            ratios=ratios,
            seed=seed,
        )

    raise ValueError(f"Unsupported raw_layout.type: {layout_type}")


def limit_pairs_by_split(pairs: list[Pair], layout: dict) -> list[Pair]:
    limits = layout.get("max_samples_per_split") or {}
    if not limits:
        return pairs

    counters: dict[str, int] = {}
    limited: list[Pair] = []
    for pair in pairs:
        limit = limits.get(pair.split)
        if limit is None:
            limited.append(pair)
            continue
        count = counters.get(pair.split, 0)
        if count >= int(limit):
            continue
        counters[pair.split] = count + 1
        limited.append(pair)
    return limited


def load_binary_mask(label_path: Path, layout: dict) -> np.ndarray:
    if label_path.suffix.lower() == ".mat":
        try:
            import scipy.io
        except ImportError as exc:
            raise RuntimeError("Install scipy before converting .mat labels.") from exc
        data = scipy.io.loadmat(label_path, squeeze_me=True, struct_as_record=False)
        value = data
        key_path = str(layout.get("mat_key", "")).split(".")
        for key in key_path:
            if not key:
                continue
            if isinstance(value, dict):
                value = value[key]
            else:
                value = getattr(value, key)
        array = np.asarray(value)
    else:
        image = Image.open(label_path)
        array = np.asarray(image)

    foreground_values = layout.get("foreground_values") or []
    if foreground_values:
        if array.ndim == 3:
            rgb = array[..., :3]
            mask = np.zeros(rgb.shape[:2], dtype=bool)
            for value in foreground_values:
                value_array = np.asarray(value, dtype=rgb.dtype)
                if value_array.ndim == 0:
                    gray = np.asarray(Image.fromarray(rgb).convert("L"))
                    mask |= gray == value_array
                    continue
                mask |= (rgb == value_array[:3]).all(axis=2)
        else:
            mask = np.isin(array, np.array(foreground_values, dtype=array.dtype))
    else:
        if array.ndim == 3:
            gray = np.asarray(Image.fromarray(array).convert("L"))
        else:
            gray = array
        threshold = int(layout.get("mask_threshold", 0))
        mask = gray > threshold

    if bool(layout.get("invert_mask", False)):
        mask = ~mask

    return mask.astype(np.uint8)


def save_image(image_path: Path, out_path: Path, image_size: int | None) -> tuple[int, int]:
    image = Image.open(image_path).convert("RGB")
    if image_size:
        image = image.resize((image_size, image_size), Image.Resampling.BILINEAR)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)
    return image.size


def save_label(label_path: Path, out_path: Path, layout: dict, image_size: int | None) -> None:
    mask = load_binary_mask(label_path, layout)
    label = Image.fromarray(mask, mode="L")
    if image_size:
        label = label.resize((image_size, image_size), Image.Resampling.NEAREST)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    label.save(out_path)


def save_mask_control(label_out_path: Path, control_out_path: Path) -> None:
    label = Image.open(label_out_path).convert("L")
    array = (np.asarray(label) > 0).astype(np.uint8) * 255
    control = Image.fromarray(np.stack([array, array, array], axis=-1), mode="RGB")
    control_out_path.parent.mkdir(parents=True, exist_ok=True)
    control.save(control_out_path)


def clear_canonical_dirs(paths: Iterable[Path], force: bool) -> None:
    for path in paths:
        if not path.exists():
            continue
        if not force:
            raise FileExistsError(f"Output exists. Use --force to overwrite: {path}")
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def convert_paired_crack_dataset(dataset: dict, root: Path, force: bool = False) -> None:
    raw_dir = resolve_project_path(dataset["raw_dir"], root=root)
    layout = dataset.get("raw_layout", {})
    seed = int(dataset.get("seed", 42))
    image_size = layout.get("image_size")
    image_size = int(image_size) if image_size else None

    canonical = dataset["canonical"]
    image_root = resolve_project_path(canonical["image_dir"], root=root)
    label_root = resolve_project_path(canonical["label_dir"], root=root)
    control_root = resolve_project_path(canonical["control_dir"], root=root)
    manifest_path = resolve_project_path(canonical["manifest"], root=root)

    clear_canonical_dirs([image_root, label_root, control_root, manifest_path], force=force)
    image_root.mkdir(parents=True, exist_ok=True)
    label_root.mkdir(parents=True, exist_ok=True)
    control_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    pairs = limit_pairs_by_split(
        collect_pairs(raw_dir=raw_dir, layout=layout, seed=seed),
        layout=layout,
    )
    counters = {split: 0 for split in SPLIT_ORDER}

    with manifest_path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            counters[pair.split] = counters.get(pair.split, 0) + 1
            index = counters[pair.split]
            filename = f"{index:06d}.png"
            image_out = image_root / pair.split / filename
            label_out = label_root / pair.split / filename
            control_out = control_root / pair.split / filename

            width, height = save_image(pair.image, image_out, image_size=image_size)
            save_label(pair.label, label_out, layout=layout, image_size=image_size)
            save_mask_control(label_out, control_out)

            record = {
                "sample_id": f"{dataset['name']}/{pair.split}/{index:06d}",
                "dataset": dataset["name"],
                "split": pair.split,
                "image": to_project_relative(image_out, root=root),
                "label": to_project_relative(label_out, root=root),
                "control": to_project_relative(control_out, root=root),
                "caption": "realistic civil infrastructure crack image",
                "width": width,
                "height": height,
                "metadata": {
                    "source_image": to_project_relative(pair.image, root=root),
                    "source_label": to_project_relative(pair.label, root=root),
                    "source_key": pair.sample_key,
                },
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"converted dataset: {dataset['name']}")
    print(f"raw_dir: {raw_dir}")
    print(f"manifest: {manifest_path}")
    print(f"splits: {counters}")

