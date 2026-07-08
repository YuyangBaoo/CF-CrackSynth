from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a tiny synthetic crack demo dataset.")
    parser.add_argument("--out", default="demo_data")
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def make_sample(size: int, seed: int) -> tuple[Image.Image, Image.Image]:
    rng = np.random.default_rng(seed)
    base = rng.normal(165, 18, size=(size, size, 3)).clip(0, 255).astype(np.uint8)
    image = Image.fromarray(base, mode="RGB")
    label = Image.new("L", (size, size), 0)
    draw_img = ImageDraw.Draw(image)
    draw_lbl = ImageDraw.Draw(label)

    x = int(rng.integers(size // 5, size // 2))
    y = int(rng.integers(size // 8, size // 4))
    points = []
    for step in range(6):
        points.append((x, y))
        x += int(rng.integers(size // 12, size // 6))
        y += int(rng.integers(-size // 12, size // 10))
        x = int(np.clip(x, 2, size - 3))
        y = int(np.clip(y, 2, size - 3))
    draw_img.line(points, fill=(35, 35, 35), width=2)
    draw_lbl.line(points, fill=1, width=2)
    return image, label


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    if out.exists() and args.overwrite:
        for child in out.iterdir():
            if child.name != "README.md":
                if child.is_dir():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for split, count in {"train": 6, "val": 2, "test": 2}.items():
        image_dir = out / "toy_crack" / split / "image"
        label_dir = out / "toy_crack" / split / "label"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            image, label = make_sample(args.image_size, seed=1000 + idx + 31 * len(rows))
            name = f"{split}_{idx:03d}.png"
            image_path = image_dir / name
            label_path = label_dir / name
            image.save(image_path)
            label.save(label_path)
            rows.append(
                {
                    "sample_id": f"toy_crack/{split}/{idx:03d}",
                    "dataset": "toy_crack",
                    "split": split,
                    "image": image_path.as_posix(),
                    "label": label_path.as_posix(),
                    "width": args.image_size,
                    "height": args.image_size,
                }
            )

    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["sample_id", "dataset", "split", "image", "label", "width", "height"],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} demo samples to {out}")


if __name__ == "__main__":
    main()
