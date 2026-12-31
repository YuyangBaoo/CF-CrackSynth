#!/usr/bin/env bash
# Provider-archive reconstruction. Read REBUILD.md and the provider terms first.
set -euo pipefail
: "${WORK:?Set WORK to the path of a private experiment directory}"
MAPS="${MAPS:-$WORK/maps}"
U="${UMIT:-$WORK/U-MiT_best_val.pth}"
S="${SAM:-$WORK/sam2.1_hiera_small.pt}"
P="$WORK/routeframes2"
Q="$WORK/routequeries2"
L="$WORK/routelog"
C="$WORK/cache"
T="$WORK/statistics"
D="$WORK/follow"
O="$WORK/predictions"
E="$O/routing_predictions.json"
Z="$C/annotations2"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
run() {
  local task="$1"
  shift
  python -B -u -m "point_checks.$task" "$@"
}

case "${1:-help}" in
  prepare)
    for f in "$U" "$S" "$WORK/fitted/learned_0.pt" "$WORK/routed/return_0.pt" "$WORK/sam_tuned/sam_decoder_0.pt"
    do test -s "$f" || { echo "Missing $f" >&2; exit 1; }; done
    run fetch_routing "$D" --check
    run route_inputs prepare "$D" "$C/candidates2" "$Z"
    run route_roster "$C/candidates2" "$P"
    run priors "$P" "$U" "$C" --only prior --panels dam cali metu
    run route_checks sites "$P" "$Q"
    run route_checks answers "$Z" "$Q"
    run route_register "$P" "$Q" "$O"
    ;;
  predict)
    run route_predict predict "$P" "$Q" "$L" "$MAPS/routing" \
      --checkpoint "$S" --direct "$WORK/sam_tuned" --fitted "$WORK/fitted" --routed "$WORK/routed"
    ;;
  seal)
    run route_predict seal "$P" "$Q" "$L" "$MAPS/routing"
    run route_register "$P" "$Q" "$O" --ledger "$L"
    ;;
  score)
    run route_score "$P" "$Q" "$L" "$MAPS/routing" "$Z" "$T/routing" "$E"
    run route_shape "$P" "$Q" "$L" "$MAPS/routing" "$Z" "$C/route_shape" "$T/reports" "$E" --workers "${WORKERS:-6}"
    ;;
  report)
    run route_report "$T/routing" --reports "$T/reports"
    ;;
  mechanism)
    run mechanism_maps "$P" "$Q" "$L" "$MAPS/mechanism" "$WORK/mlog" \
      --checkpoint "$S" --direct "$WORK/sam_tuned" --routed "$WORK/routed" --counts "$WORK/counts"
    run mechanism_score "$P" "$Q" "$L" "$MAPS/mechanism" "$WORK/mlog" "$Z" "$T"
    run mechanism_report "$T"
    ;;
  *)
    echo "Use prepare, predict, seal, score, report or mechanism" >&2
    exit 2;;
esac
