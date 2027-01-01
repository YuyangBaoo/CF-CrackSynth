#!/usr/bin/env bash
# Optional source fitting only. Run in an isolated working directory, outside archived inputs.
# This is not launched by the CPU numerical replay.
set -euo pipefail
: "${BANK:?Set BANK to the reconstruction workspace with points/ and source/}"
: "${SAM:?Set SAM to the provider checkpoint sam2.1_hiera_small.pt}"
: "${DEST:?Set DEST to a new output directory for fit reconstruction}"
if [[ -e "$DEST" ]]; then echo "Choose an unused DEST" >&2; exit 2; fi
mkdir -p "$DEST"
# Keep hint generation separate from the read-only source bank.
mkdir -p "$DEST/bank"
ln -s "$(realpath "$BANK")/source" "$DEST/bank/source"
ln -s "$(realpath "$BANK")/points" "$DEST/bank/points"
python -B -m point_checks.sam_features "$BANK/source" "$SAM" "$DEST/features" --block 4
for s in 0 1 2; do
  python -B -m point_checks.fit "$BANK/points" "$DEST/fitted" --seed "$s" --arms learned
  if [[ "$s" == 0 ]]; then
    python -B -m point_checks.convolution "$DEST/bank" "$DEST/fitted" --seed 0 --profile --prepare
  else
    python -B -m point_checks.convolution "$DEST/bank" "$DEST/fitted" --seed "$s" --profile
  fi
  python -B -m point_checks.sam_train "$BANK/source" "$BANK/points" "$DEST/features" "$SAM" "$DEST/sam_tuned" --seed "$s" --steps 8000
  python -B -m point_checks.context_bank "$BANK" "$DEST/features" "$SAM" "$DEST/sam_tuned" "$DEST/contexts" --seed "$s"
  python -B -m point_checks.context_fit "$BANK/points" "$DEST/contexts" "$DEST/routed" --seed "$s" --routes return omit
done
