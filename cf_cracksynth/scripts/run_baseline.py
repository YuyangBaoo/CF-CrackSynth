from __future__ import annotations

import argparse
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

from cf_cracksynth.utils.config import load_config  # noqa: E402
from cf_cracksynth.utils.paths import resolve_project_path  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a third-party baseline adapter config.")
    parser.add_argument("--method", required=True, help="Comparison method name.")
    parser.add_argument("--config", default="configs/local.yaml", help="Path relative to comparisons.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve_project_path(Path(args.config), root=ROOT)
    cfg = load_config(config_path)
    data_cfg = cfg["data"]
    manifest_value = data_cfg.get("manifest") or data_cfg.get("source_manifest")
    if not manifest_value:
        raise KeyError("Expected data.manifest or data.source_manifest in config.")
    manifest = resolve_project_path(manifest_value, root=ROOT)
    target_manifest = None
    synthetic_manifest = None
    if data_cfg.get("target_manifest"):
        target_manifest = resolve_project_path(data_cfg["target_manifest"], root=ROOT)
    if data_cfg.get("synthetic_manifest"):
        synthetic_manifest = resolve_project_path(data_cfg["synthetic_manifest"], root=ROOT)
    run_dir = resolve_project_path(cfg["output"]["run_dir"], root=ROOT)
    output_dir = resolve_project_path(cfg["output"]["output_dir"], root=ROOT)
    run_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Method: {args.method}")
    print(f"Project root: {ROOT}")
    print(f"Config: {config_path}")
    print(f"Source manifest: {manifest}")
    if target_manifest is not None:
        print(f"Target manifest: {target_manifest}")
    if synthetic_manifest is not None:
        print(f"Synthetic manifest: {synthetic_manifest}")
    print(f"Run dir: {run_dir}")
    print(f"Output dir: {output_dir}")
    print("This command validates adapter paths; it does not execute a paper baseline.")
    print("Obtain the selected baseline from its official repository before integration.")


if __name__ == "__main__":
    main()


