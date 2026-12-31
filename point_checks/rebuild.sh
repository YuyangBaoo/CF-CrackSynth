#!/usr/bin/env bash
# Single-device reproduction from the provider archives. Use the repository root.
# Inputs are described in REBUILD.md. No job runs when this file is imported.
set -euo pipefail
: "${WORK:?Set WORK to a private experiment directory}"
case "${1:-help}" in
  prepare|predict) : "${ANCHORS:?Set ANCHORS to the parent of cracktree260/0/anchor.pt}";;
esac
MAPS="${MAPS:-$WORK/maps}"
U="${UMIT:-$WORK/U-MiT_best_val.pth}"
S="${SAM:-$WORK/sam2.1_hiera_small.pt}"
F="$WORK/fitted"
A="$WORK/surveys"
X="$WORK/size41"
R="$WORK/datasets"
T="$WORK/statistics"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

run() {
  local stage="$1"
  shift
  python -B -u -m "point_checks.$stage" "$@"
}

checks() {
  local panel="$1"
  shift
  run checks sites "$panel" "$@"
  run checks seal-sites "$panel" "$@"
}
answers() {
  local panel="$1"
  shift
  run checks answers "$panel" --datasets "$R" "$@"
  run checks seal-answers "$panel" "$@"
}
decode() {
  local panel="$1" key="$2"
  shift 2
  run decoder_maps "$panel" "$MAPS/$key" "$WORK/${key}_ledger" --checkpoint "$S" \
      --fitted "$F" --direct "$WORK/sam_tuned" --image "$WORK/sam_image" "$@"
}

case "${1:-help}" in
  prepare)
    for f in "$U" "$S" "$ANCHORS/cracktree260/0/anchor.pt" "$F/learned_0.pt" \
      "$WORK/sam_tuned/sam_decoder_0.pt" "$WORK/sam_image/sam_decoder_0.pt" "$WORK/contrast/unit_0.pt"
    do test -s "$f" || { echo "Missing $f" >&2; exit 1; }; done
    test ! -e "$A" || { echo "Use a fresh experiment directory" >&2; exit 1; }
    run fetch "$R" --check
    run roster "$R" "$WORK" --extra
    run priors "$A" "$U" "$ANCHORS"
    run priors "$X" "$U" "$ANCHORS" --panels dense
    checks "$A"
    checks "$X" --panels dense
    run eight sites "$A" "$WORK/eight"
    run fixed_run sites "$WORK"
    answers "$A"
    answers "$X" --panels dense
    run eight answers "$A" "$WORK/eight" --datasets "$R"
    run fixed_run answers "$WORK"
    run receipt "$A" "$X" "$WORK/inputs"
    ;;
  predict)
    run inference "$A" "$MAPS/major" "$WORK/ledger" --fitted "$F" --sam "$S"
    run inference "$X" "$MAPS/extra" "$WORK/extra_ledger" --fitted "$F" --sam "$S" --panels dense
    run additional_maps "$A" "$WORK/eight" "$MAPS/diagnostics" "$WORK/aux_ledger" \
      --fitted "$F" --contrast "$WORK/contrast" --anchors "$ANCHORS"
    run fixed_run predict "$WORK" --maps "$MAPS"
    decode "$A" decoder
    decode "$X" decoder_extra --panels dense
    ;;
  seal)
    run inference "$A" "$MAPS/major" "$WORK/ledger" --seal
    run inference "$X" "$MAPS/extra" "$WORK/extra_ledger" --panels dense --seal
    run additional_maps "$A" "$WORK/eight" "$MAPS/diagnostics" "$WORK/aux_ledger" --seal
    run fixed_run seal "$WORK" --maps "$MAPS"
    decode "$A" decoder --seal
    decode "$X" decoder_extra --panels dense --seal
    run map_record "$WORK" "$WORK/predictions"
    ;;
  score)
    run observations "$WORK" "$MAPS"
    run observations "$WORK" "$MAPS" --extra --panels dense
    run evaluation "$WORK" "$MAPS"
    run evaluation "$WORK" "$MAPS" --extra --panels dense
    run quota_eval "$WORK" --maps "$MAPS"
    run within "$WORK" --maps "$MAPS"
    run spatial "$WORK" "$MAPS"
    run spatial "$WORK" "$MAPS" --extra --panels dense
    run spatial "$WORK" "$MAPS" --merge
    run spatial "$WORK" "$MAPS" --extra --panels dense --merge
    run spatial_controls "$WORK" "$MAPS"
    run spatial_controls "$WORK" "$MAPS" --merge
    ;;
  audit)
    run direct_pixels "$WORK" "$MAPS"
    run withdrawal "$WORK" "$MAPS" "$S" "$F" "$WORK/sam_tuned" "$WORK/withdrawal"
    ;;
  report)
    run summarize "$T"
    run summarize "$T" --extra --panels dense
    run quota_eval "$T" --report
    run within "$T" --report
    run summarize "$T" --contrasts
    run merge_resolution "$T"
    run decisions "$T"
    run examples "$T"
    run overview "$T"
    run spatial_controls "$WORK" "$MAPS" --report
    run lot_misses "$T"
    run prioritize "$T" --save "$T/reports"
    ;;
  audit-report)
    run compare_pixels "$WORK/independent_replay" "$T"
    run withdrawal_report "$WORK/withdrawal" "$T"
    ;;
  *)
    echo 'Usage: bash point_checks/rebuild.sh prepare|predict|seal|score|report|audit|audit-report' >&2
    exit 2;;
esac
