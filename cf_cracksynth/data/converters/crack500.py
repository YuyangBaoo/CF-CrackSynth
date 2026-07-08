from __future__ import annotations

import json
from pathlib import Path

from cf_cracksynth.data.converters._crack_common import (
    SPLIT_ORDER,
    clear_canonical_dirs,
    save_image,
    save_label,
    save_mask_control,
)
from cf_cracksynth.utils.paths import resolve_project_path, to_project_relative


EXPECTED_SPLITS = {"train": 1896, "val": 348, "test": 1124}


def find_crack500_root(raw_dir: Path, layout: dict) -> Path:
    for candidate in layout.get("root_candidates", ["CRACK500"]):
        path = raw_dir / candidate
        if path.exists():
            return path

    matches = [path for path in raw_dir.rglob("CRACK500") if path.is_dir()]
    if matches:
        return sorted(matches, key=lambda item: len(item.parts))[0]
    raise FileNotFoundError(f"Could not find CRACK500 root under: {raw_dir}")


def convert(dataset: dict, root: Path, force: bool = False) -> None:
    raw_dir = resolve_project_path(dataset["raw_dir"], root=root)
    layout = dataset.get("raw_layout", {})
    image_size = layout.get("image_size")
    image_size = int(image_size) if image_size else None
    image_suffix = str(layout.get("image_suffix", ".jpg"))
    label_suffix = str(layout.get("label_suffix", ".png"))
    split_names = layout.get(
        "split_names",
        {"train": "traincrop/traincrop", "val": "valcrop/valcrop", "test": "testcrop/testcrop"},
    )

    crack500_root = find_crack500_root(raw_dir, layout)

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

    counters = {split: 0 for split in SPLIT_ORDER}
    with manifest_path.open("w", encoding="utf-8") as handle:
        for split in SPLIT_ORDER:
            split_dir = crack500_root / split_names.get(split, split)
            if not split_dir.exists():
                raise FileNotFoundError(f"Missing CRACK500 split directory: {split_dir}")

            images = sorted(split_dir.glob(f"*{image_suffix}"))
            for image_path in images:
                label_path = image_path.with_suffix(label_suffix)
                if not label_path.exists():
                    raise FileNotFoundError(f"Missing CRACK500 label for {image_path}: {label_path}")

                counters[split] += 1
                index = counters[split]
                filename = f"{index:06d}.png"
                image_out = image_root / split / filename
                label_out = label_root / split / filename
                control_out = control_root / split / filename

                width, height = save_image(image_path, image_out, image_size=image_size)
                save_label(label_path, label_out, layout=layout, image_size=image_size)
                save_mask_control(label_out, control_out)

                record = {
                    "sample_id": f"{dataset['name']}/{split}/{index:06d}",
                    "dataset": dataset["name"],
                    "split": split,
                    "image": to_project_relative(image_out, root=root),
                    "label": to_project_relative(label_out, root=root),
                    "control": to_project_relative(control_out, root=root),
                    "caption": "realistic pavement crack image",
                    "width": width,
                    "height": height,
                    "metadata": {
                        "source_image": to_project_relative(image_path, root=root),
                        "source_label": to_project_relative(label_path, root=root),
                        "source_key": image_path.stem,
                    },
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"converted dataset: {dataset['name']}")
    print(f"raw_dir: {raw_dir}")
    print(f"crack500_root: {crack500_root}")
    print(f"manifest: {manifest_path}")
    print(f"splits: {counters}")

    for split, expected in EXPECTED_SPLITS.items():
        if counters.get(split) != expected:
            print(f"warning: expected {expected} {split} samples, got {counters.get(split)}")

