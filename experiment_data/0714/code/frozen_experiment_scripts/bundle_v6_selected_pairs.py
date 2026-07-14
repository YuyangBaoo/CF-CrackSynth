#!/usr/bin/env python3
"""Copy only the selected V6 figure-pair assets into a compact audit bundle."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
import sys


def find_root() -> Path:
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists() and (parent / "database").exists():
            if str(parent) not in sys.path:
                sys.path.insert(0, str(parent))
            return parent
    raise RuntimeError("Could not locate project root")


ROOT = find_root()
SELECTION_ROOT = ROOT / "supplement_results_v6/figure_selection"
FIELDS = {
    "positive_image": "i_plus",
    "negative_image": "i0",
    "label": "injected_mask",
    "support_mask": "support",
    "surface_mask": "surface",
    "valid_mask": "valid",
    "ignore_mask": "ignore",
}


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-n", type=int, default=0, help="Bundle the top N candidates per route instead of winners only")
    args = parser.parse_args()
    if args.top_n > 0:
        selected_path = SELECTION_ROOT / "top10_candidates_per_route.csv"
        rows = [
            row
            for row in csv.DictReader(selected_path.open(encoding="utf-8"))
            if int(row["rank"]) <= args.top_n
        ]
        expected_pairs = 7 * args.top_n
        asset_root = SELECTION_ROOT / f"candidate_assets_top{args.top_n}"
        label_prefix = f"candidate_top{args.top_n}"
    else:
        selected_path = SELECTION_ROOT / "selected_pairs.csv"
        rows = list(csv.DictReader(selected_path.open(encoding="utf-8")))
        expected_pairs = 7
        asset_root = SELECTION_ROOT / "selected_assets"
        label_prefix = "selected"
    if len(rows) != expected_pairs:
        raise RuntimeError(f"Expected {expected_pairs} figure pairs, found {len(rows)}")
    if asset_root.exists():
        shutil.rmtree(asset_root)
    asset_root.mkdir(parents=True)

    manifest = []
    for row in rows:
        route = f"{row['source']}_to_{row['target']}"
        sample = row["sample_id"].replace("/", "_")
        destination = asset_root / route
        destination.mkdir(parents=True, exist_ok=True)
        for field, label in FIELDS.items():
            source = resolve(row[field])
            if not source.exists():
                raise FileNotFoundError(source)
            output = destination / f"{sample}__{label}{source.suffix.lower()}"
            shutil.copy2(source, output)
            manifest.append(
                {
                    "source": row["source"],
                    "target": row["target"],
                    "sample_id": row["sample_id"],
                    "asset": label,
                    "path": output.relative_to(ROOT).as_posix(),
                    "sha256": digest(output),
                    "bytes": output.stat().st_size,
                }
            )

    with (SELECTION_ROOT / f"{label_prefix}_asset_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (SELECTION_ROOT / f"{label_prefix}_asset_verification.json").write_text(
        json.dumps(
            {
                "status": "passed",
                "selected_pairs": len(rows),
                "assets": len(manifest),
                "expected_assets": len(rows) * len(FIELDS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"selected_pairs": len(rows), "assets": len(manifest), "asset_root": str(asset_root)}, indent=2))


if __name__ == "__main__":
    main()
