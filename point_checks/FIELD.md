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

## Apply the shared-mask update

Use the same CSV format and the exact work order above. Set WORK to the directory with `sam_tuned` and `routed` extracted as in [REBUILD.md](REBUILD.md), and SAM to the path of the original Hiera Small checkpoint. The following second option needs CUDA. Select the model and draw in advance.

```bash
python -B -m point_checks.field request photo.png "$UMIT" lot/p1 --exact 128
# Fill the crack column of a copy of lot/p1/checks.csv and save it as replies.csv.
python -B -m point_checks.route_field apply lot/p1 replies.csv "$WORK" "$SAM" --seed 0
python -B -m point_checks.field lot lot/*/eight-0/audit.json
```

The program reads 128 binary replies, runs one image encoder and decodes eight masks with 112 replies each. For each query it uses 15 more replies and excludes its own group from both paths. This is the `return` predictor of the follow-up. See [route_field.py](route_field.py). A fixed-count work order gives a missed-area estimate. The second-moment estimator derived for independent checks requires the other design. The lot program reports totals and rates per 10,000 original pixels. For the particular rate in the follow-up table use 10,000 times the signed miss estimate divided by `unchecked` before taking its absolute value. A reviewer can choose which predictor to deploy using earlier development examples. Avoid choosing the predictor in response to the audit being reported.

## Reproduce the worked example

Use the photograph `masonry_crack_041.jpg` and the mask `masonry_crack_041_mask.png` in the [UK masonry archive](https://doi.org/10.5281/zenodo.18458458). Assign their locations to PHOTO and LABEL. This is a development example on a single complete photograph. No provider image is in this release.

```bash
python -B -m point_checks.trace_readings "$PHOTO" "$LABEL" "$UMIT" "$WORK/fitted" "$WORK/draw1"
python -B -m point_checks.route_field example "$PHOTO" "$LABEL" "$UMIT" "$WORK" "$SAM" "$WORK/draw2.npz"
```

Crop bounds are x from 1610 up to 2650, y from 1410 up to 2190, with the upper bounds excluded. In draw1, A and B are entries 60 and 57 with zero-based indexing. Use the `probability` function in [audit.py](audit.py) on the quantized logit at A, then on its single and paired withdrawals. The values are 0.928, 0.152 and 0.084. For the bar chart use `weight[60,60]`, `weight[60,57]`, and the remainder of `mass[60,:,0]`. The independent draw selected 139 points with six positives. The second command uses exactly 128 points with the example-specific key in [route_field.py](route_field.py). Site B now belongs to group 12 in block 4 and is unchecked. Its cell gives scores 0.532 and 0.710. Both exceed the zero-logit decision threshold. The two panels illustrate different draws.
