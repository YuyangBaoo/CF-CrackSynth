from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from cf_cracksynth.utils.paths import find_project_root, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build RGB topology controls from binary labels.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument(
        "--out-root",
        default="",
        help="Optional project-relative output root. If omitted, overwrite each record's control path.",
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def topology_rgb(mask: np.ndarray) -> np.ndarray:
    try:
        from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, gaussian_filter
        from skimage.morphology import skeletonize
    except ImportError as exc:
        raise RuntimeError(
            "Install topology dependencies first: python -m pip install -e .[topology]"
        ) from exc

    binary = mask > 0
    dilated = binary_dilation(binary, iterations=1)
    eroded = binary_erosion(binary, iterations=1)
    boundary = np.logical_xor(dilated, eroded)
    skeleton = skeletonize(binary)

    distance = distance_transform_edt(dilated)
    if distance.max() > 0:
        distance = distance / distance.max()

    halo = gaussian_filter(binary.astype(np.float32), sigma=2)
    if halo.max() > 0:
        halo = halo / halo.max()

    red = (distance * 255).astype(np.uint8)
    green = (skeleton.astype(np.uint8) * 255).astype(np.uint8)
    blue = np.maximum(
        boundary.astype(np.uint8) * 255,
        (halo * 128).astype(np.uint8),
    )
    return np.stack([red, green, blue], axis=-1)


def output_path_for_record(record: dict, root: Path, out_root: Path | None) -> Path:
    if out_root is None:
        value = record.get("control")
        if not value:
            raise ValueError(f"Record has no control path: {record.get('sample_id')}")
        return resolve_project_path(value, root=root)

    dataset = record["dataset"]
    split = record["split"]
    name = Path(record["label"]).name
    return out_root / dataset / split / name


def main() -> None:
    args = parse_args()
    root = find_project_root()
    manifest = resolve_project_path(args.manifest, root=root)
    records = load_records(manifest)
    out_root = resolve_project_path(args.out_root, root=root) if args.out_root else None

    for index, record in enumerate(records, start=1):
        label_path = resolve_project_path(record["label"], root=root)
        output_path = output_path_for_record(record, root=root, out_root=out_root)
        if output_path.exists() and not args.force:
            raise FileExistsError(f"Control exists. Use --force to overwrite: {output_path}")

        mask = np.asarray(Image.open(label_path).convert("L"))
        control = topology_rgb(mask)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(control, mode="RGB").save(output_path)
        if index % 500 == 0:
            print(f"processed {index} records")

    print(f"topology controls written for {len(records)} records")


if __name__ == "__main__":
    main()


