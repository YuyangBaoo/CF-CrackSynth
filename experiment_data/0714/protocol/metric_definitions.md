
# Metric and aggregation definitions

- The primary benchmark contains 20 off-diagonal source-to-target cells. Five
  diagonal cells are supplementary.
- Every method/cell is evaluated for seeds 0, 1, and 2. Metrics are averaged
  across seeds inside a cell before the 20 off-diagonal cell means are averaged.
- `fp_rate` is the evaluated-image pixel false-positive fraction.
- `hard_bg_fp_rate` is the diagnostic predicted-positive fraction on the mined
  hard-background pool; it is not an independent target-test measure.
- Independent FROC uses target-test images, thresholds 0.1 through 0.9, a
  3-pixel tolerance band, and minimum component area 16.
- RDD2022 uses the frozen source-validation threshold and minimum component
  area 25. Its `micro_box_recall` uses the public road-damage boxes and is a
  cross-task stress-test measure, not pixel-level crack recall.
- The nominal `FP <= 0.010` evaluator retains its stored fallback when none of
  the sampled thresholds is feasible. This occurs in 26 of 480 run-level
  off-diagonal points and must not be interpreted as universal budget
  feasibility.
