# Use one photograph

The [field program](field.py) takes a photograph, issues locations and accepts a CSV containing replies. The outputs use the same model and estimator as the survey. For this example obtain the U-MiT detector and FittedPointModels.zip as described in the [input guide](REBUILD.md). Extract the fitted directory. CPU and CUDA are both supported.

```bash
python -B -m point_checks.field request photo.png "$UMIT" lot/img1 --expected 128 --device cpu
```

Use a new directory for each photograph. For an exact work order use `--exact 128` in place of `--expected 128`. The first design varies the number of checks, and the second draws one per group. Select one design, budget and fit before reading any replies.

1. Make a copy of lot/img1/checks.csv named replies.csv. The columns are image identifier, column, row and crack. Coordinates are zero-based pixels of the stored raster, with the origin at the upper left. View it without applying EXIF rotations. A one-pixel query can refer to the background alongside a visible crack.
2. Enter 1 for a crack or 0 for background in the crack column. Return every row. Missing readings, duplicate locations and unknown identifiers are rejected. For a reproducible simulation, read a compatible binary reference at just the requested pixels. The research comparisons used this option.
3. Generate the corrected map and the audit. Combine distinct photographs using the same fitted state and independent samples.

```bash
python -B -m point_checks.field map lot/img1 replies.csv "$WORK/fitted" --seed 0 --device cpu
python -B -m point_checks.field lot lot/*/map-0/audit.json
```

**Reading the output.** marked.png gives the binary result in original image coordinates, with the observed values restored at the inspected pixels. inspected.png identifies those locations. The reported missed count and gain in correctly marked area concern only the uninspected pixels. Positive estimated savings indicate fewer background pixels flagged than by the original five-view detector. Changes may be positive or negative. No reference mask is used by the program.

For an inspection lot, use the aggregate missed count per 10,000 pixels of original area. A negative value is a possible sampling fluctuation. The independent-draw option also estimates mean squared error across possible samples, including the interaction of replies. This is a signed estimate of a repeated-sampling property. The fixed-count option has its own unbiased first-moment calculation. The audit refers to the decision at zero logit. One cannot use a test-set 1% false-positive crossing as a prospective field cutoff.
