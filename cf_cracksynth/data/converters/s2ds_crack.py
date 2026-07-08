from __future__ import annotations

import json
import shutil
from pathlib import Path

from cf_cracksynth.data.converters._crack_common import (
    SPLIT_ORDER,
    clear_canonical_dirs,
    save_image,
    save_label,
    save_mask_control,
)
from cf_cracksynth.utils.paths import resolve_project_path, to_project_relative


def convert(dataset: dict, root: Path, force: bool = False) -> None:
    raw_dir = resolve_project_path(dataset["raw_dir"], root=root)
    layout = dataset.get("raw_layout", {})
    split_names = layout.get("split_names", {split: split for split in SPLIT_ORDER})
    image_suffix = layout.get("image_suffix", ".png")
    label_suffix = layout.get("label_suffix", "_lab.png")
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

    counters = {split: 0 for split in SPLIT_ORDER}
    with manifest_path.open("w", encoding="utf-8") as handle:
        for split in SPLIT_ORDER:
            split_dir = raw_dir / split_names.get(split, split)
            if not split_dir.exists():
                raise FileNotFoundError(f"Missing S2DS split directory: {split_dir}")

            image_paths = sorted(
                path
                for path in split_dir.glob(f"*{image_suffix}")
                if not path.name.endswith(label_suffix)
            )
            for image_path in image_paths:
                label_path = image_path.with_name(f"{image_path.stem}{label_suffix}")
                if not label_path.exists():
                    continue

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
                    "caption": "realistic concrete surface crack image",
                    "width": width,
                    "height": height,
                    "metadata": {
                        "source_image": to_project_relative(image_path, root=root),
                        "source_label": to_project_relative(label_path, root=root),
                        "source_key": image_path.stem,
                    },
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    if not any(counters.values()):
        shutil.rmtree(image_root, ignore_errors=True)
        shutil.rmtree(label_root, ignore_errors=True)
        shutil.rmtree(control_root, ignore_errors=True)
        manifest_path.unlink(missing_ok=True)
        raise FileNotFoundError(f"No S2DS image/label pairs found under: {raw_dir}")

    print(f"converted dataset: {dataset['name']}")
    print(f"raw_dir: {raw_dir}")
    print(f"manifest: {manifest_path}")
    print(f"splits: {counters}")


