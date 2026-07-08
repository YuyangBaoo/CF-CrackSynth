from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import json
from pathlib import Path

from cf_cracksynth.utils.config import load_config
from cf_cracksynth.utils.paths import find_project_root, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Release workflow wrapper.")
    parser.add_argument("--config", default="configs/demo_cpu.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = find_project_root()
    cfg = load_config(resolve_project_path(args.config, root=root))
    run_dir = resolve_project_path(cfg.get("output", {}).get("run_dir", "runs/demo"), root=root)
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "project_root": str(root),
        "config": args.config,
        "device": args.device,
        "dry_run": args.dry_run,
        "source_manifest": cfg.get("data", {}).get("source_manifest"),
        "target_manifest": cfg.get("data", {}).get("target_manifest"),
        "cf_manifest": cfg.get("data", {}).get("cf_manifest"),
    }
    (run_dir / "workflow_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if args.dry_run:
        return
    print("Full training is intentionally launched through tools/train_*.py commands.")


if __name__ == "__main__":
    main()
