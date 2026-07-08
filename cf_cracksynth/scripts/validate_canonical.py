from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from cf_cracksynth.utils.paths import find_project_root, resolve_project_path


REQUIRED_FIELDS = {"sample_id", "dataset", "split", "image"}
PATH_FIELDS = ("image", "label", "control")
VALID_SPLITS = {"train", "val", "test", "trainval", "unspecified"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate canonical JSONL manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--csv-manifest", action="store_true")
    parser.add_argument("--no-existence-check", action="store_true")
    parser.add_argument("--inspect-images", action="store_true")
    return parser.parse_args()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from exc
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{line_number}: record must be an object")
            records.append(record)
    return records


def load_csv(path: Path) -> list[dict[str, Any]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def validate_record(record: dict[str, Any], line_number: int, root: Path, check_exists: bool) -> None:
    missing = REQUIRED_FIELDS - set(record)
    if missing:
        raise ValueError(f"line {line_number}: missing required fields: {sorted(missing)}")

    split = record["split"]
    if split not in VALID_SPLITS:
        raise ValueError(f"line {line_number}: invalid split: {split}")

    for field in PATH_FIELDS:
        value = record.get(field)
        if not value:
            continue
        path = Path(value)
        if path.is_absolute():
            raise ValueError(f"line {line_number}: {field} must be project-relative: {value}")
        resolved = resolve_project_path(path, root=root)
        if check_exists and not resolved.exists():
            raise FileNotFoundError(f"line {line_number}: missing {field}: {resolved}")


def inspect_images(records: list[dict[str, Any]], root: Path) -> None:
    try:
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError("Install Pillow first: python -m pip install -e .") from exc

    for index, record in enumerate(records, start=1):
        for field in PATH_FIELDS:
            value = record.get(field)
            if not value:
                continue
            path = resolve_project_path(value, root=root)
            with Image.open(path) as image:
                image.verify()
            if index % 500 == 0:
                print(f"inspected {index} records")


def main() -> None:
    args = parse_args()
    root = find_project_root()
    manifest = resolve_project_path(args.manifest, root=root)
    records = load_csv(manifest) if args.csv_manifest else load_jsonl(manifest)
    seen: set[str] = set()
    splits: dict[str, int] = {}

    for line_number, record in enumerate(records, start=1):
        validate_record(record, line_number, root, check_exists=not args.no_existence_check)
        sample_id = str(record["sample_id"])
        if sample_id in seen:
            raise ValueError(f"line {line_number}: duplicate sample_id: {sample_id}")
        seen.add(sample_id)
        split = str(record["split"])
        splits[split] = splits.get(split, 0) + 1

    if args.inspect_images:
        inspect_images(records, root)

    print(f"manifest: {manifest}")
    print(f"records: {len(records)}")
    print(f"splits: {splits}")
    print("canonical validation passed")


if __name__ == "__main__":
    main()

