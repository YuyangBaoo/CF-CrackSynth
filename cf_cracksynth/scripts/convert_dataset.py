from __future__ import annotations

import argparse
import importlib

from cf_cracksynth.utils.config import load_config
from cf_cracksynth.utils.paths import find_project_root, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert a raw dataset into the canonical protocol.")
    parser.add_argument("--dataset", required=True, help="Dataset name from configs/datasets.yaml.")
    parser.add_argument("--config", default="configs/datasets.yaml")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def find_dataset(config: dict, name: str) -> dict:
    for item in config.get("datasets", []):
        if isinstance(item, dict) and item.get("name") == name:
            return item
    raise KeyError(f"Dataset not found in config: {name}")


def main() -> None:
    args = parse_args()
    root = find_project_root()
    config = load_config(resolve_project_path(args.config, root=root))
    dataset = find_dataset(config, args.dataset)

    module_name = f"cf_cracksynth.data.converters.{args.dataset}"
    try:
        converter = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"No converter found for {args.dataset}. "
            f"Create cf_cracksynth/data/converters/{args.dataset}.py from template.py."
        ) from exc

    converter.convert(dataset=dataset, root=root, force=args.force)


if __name__ == "__main__":
    main()

