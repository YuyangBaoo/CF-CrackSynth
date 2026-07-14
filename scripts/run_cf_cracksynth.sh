#!/usr/bin/env bash
set -euo pipefail

PRESET="dry"
DEVICE="cpu"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

if [[ "$PRESET" != "dry" ]]; then
  echo "Only the synthetic dry-run preset is exposed by this public wrapper." >&2
  echo "Use experiment_data/0714/code/frozen_experiment_scripts for V6 provenance." >&2
  exit 2
fi

python tools/make_demo_dataset.py --out demo_data --image-size 96 --overwrite
python tools/run_full_pipeline.py --config configs/demo_cpu.yaml --device "$DEVICE" --dry-run
