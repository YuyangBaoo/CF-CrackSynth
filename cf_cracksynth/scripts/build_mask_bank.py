from __future__ import annotations

import argparse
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
from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, label  # noqa: E402
from skimage.morphology import skeletonize  # noqa: E402

from cf_cracksynth.utils.paths import resolve_project_path, to_project_relative  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a crack mask bank from canonical source masks.")
    parser.add_argument("--source-manifest", default="database/canonical/manifests/cfd.jsonl")
    parser.add_argument("--split", default="train")
    parser.add_argument("--out-dir", default="data/mask_bank/cfd")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-masks", type=int, default=0)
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


def save_gray(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array.astype(np.uint8), mode="L").save(path)


def build_maps(mask: np.ndarray) -> dict[str, np.ndarray | float | int]:
    binary = mask > 0
    skel = skeletonize(binary)
    boundary = binary_dilation(binary, iterations=1) ^ binary_erosion(binary, iterations=1)
    distance = distance_transform_edt(binary)
    if distance.max() > 0:
        distance = distance / distance.max()
    components, component_count = label(binary)
    _ = components
    return {
        "mask": binary.astype(np.uint8) * 255,
        "skeleton": skel.astype(np.uint8) * 255,
        "boundary": boundary.astype(np.uint8) * 255,
        "distance": (distance * 255).astype(np.uint8),
        "coverage": float(binary.mean()),
        "component_count": int(component_count),
        "skeleton_pixels": int(skel.sum()),
    }


def main() -> None:
    args = parse_args()
    records = [record for record in load_manifest(args.source_manifest) if record["split"] == args.split]
    if args.max_masks > 0 and len(records) > args.max_masks:
        random.Random(args.seed).shuffle(records)
        records = records[: args.max_masks]
    if not records:
        raise RuntimeError(f"No source masks for split={args.split}")

    out_dir = resolve_project_path(args.out_dir, root=ROOT)
    for subdir in ("masks", "skeletons", "boundaries", "distances"):
        (out_dir / subdir).mkdir(parents=True, exist_ok=True)

    metadata_path = out_dir / "metadata.jsonl"
    with metadata_path.open("w", encoding="utf-8") as handle:
        for index, record in enumerate(records, start=1):
            label_path = resolve_project_path(record["label"], root=ROOT)
            label_image = Image.open(label_path).convert("L").resize(
                (args.image_size, args.image_size),
                Image.Resampling.NEAREST,
            )
            maps = build_maps(np.asarray(label_image))
            filename = f"{index:06d}.png"
            paths = {
                "mask": out_dir / "masks" / filename,
                "skeleton": out_dir / "skeletons" / filename,
                "boundary": out_dir / "boundaries" / filename,
                "distance": out_dir / "distances" / filename,
            }
            for key, path in paths.items():
                save_gray(maps[key], path)

            item = {
                "mask_id": f"{args.split}/{index:06d}",
                "source_sample_id": record["sample_id"],
                "source_label": record["label"],
                "mask": to_project_relative(paths["mask"], root=ROOT),
                "skeleton": to_project_relative(paths["skeleton"], root=ROOT),
                "boundary": to_project_relative(paths["boundary"], root=ROOT),
                "distance": to_project_relative(paths["distance"], root=ROOT),
                "coverage": maps["coverage"],
                "component_count": maps["component_count"],
                "skeleton_pixels": maps["skeleton_pixels"],
            }
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(json.dumps({
        "out_dir": str(out_dir),
        "records": len(records),
        "metadata": str(metadata_path),
    }, indent=2))


if __name__ == "__main__":
    main()


