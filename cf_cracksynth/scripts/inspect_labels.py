from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from cf_cracksynth.utils.paths import find_project_root, resolve_project_path


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect raw label values or colors.")
    parser.add_argument("--label-dir", required=True, help="Project-relative label directory.")
    parser.add_argument("--max-files", type=int, default=20)
    parser.add_argument("--max-values", type=int, default=30)
    return parser.parse_args()


def iter_label_files(label_dir: Path) -> list[Path]:
    files: list[Path] = []
    for extension in IMAGE_EXTENSIONS:
        files.extend(label_dir.rglob(f"*{extension}"))
    return sorted(path for path in files if path.is_file())


def summarize_file(path: Path, max_values: int) -> None:
    with Image.open(path) as image:
        array = np.asarray(image)
    print(f"\n{path}")
    print(f"  shape: {array.shape}, dtype: {array.dtype}")

    if array.ndim == 2:
        values, counts = np.unique(array, return_counts=True)
        pairs = list(zip(values.tolist(), counts.tolist()))
        print(f"  unique gray values: {pairs[:max_values]}")
        if len(pairs) > max_values:
            print(f"  ... {len(pairs) - max_values} more values")
        return

    flat = array.reshape(-1, array.shape[-1])
    counter: Counter[tuple[int, ...]] = Counter(map(tuple, flat.tolist()))
    most_common = counter.most_common(max_values)
    print(f"  common colors: {most_common}")
    if len(counter) > max_values:
        print(f"  ... {len(counter) - max_values} more colors")


def main() -> None:
    args = parse_args()
    root = find_project_root()
    label_dir = resolve_project_path(args.label_dir, root=root)
    files = iter_label_files(label_dir)
    if not files:
        raise FileNotFoundError(f"No label image files found under: {label_dir}")

    print(f"label_dir: {label_dir}")
    print(f"files found: {len(files)}")
    for path in files[: args.max_files]:
        summarize_file(path, max_values=args.max_values)


if __name__ == "__main__":
    main()


