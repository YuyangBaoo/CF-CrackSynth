# Could different cutoffs recover the observed operating gain?

This is a **post hoc** pixel comparison using the existing numerical release. It changes no model, decision, test sample or primary outcome. It complements the checks at 1% background false-positive rate (FPR) and across 0.5–2%. The observed operating FPR is lower.

## Comparison

For each archive, draw and fit separately, take the number of unchecked background pixels marked by the locked full update R. Allow a decoder comparator this many false pixels in expectation. Give it the dense evaluation labels to choose policies. A policy sets a single threshold on one recorded score field for a whole lot. The four decoder fields are the direct source-tuned SAM 2.1 mask D, the same selection rule as R applied to D (S), and two uniform component charges of 0.5 and 1. R uses the updated field with the original region rule. Its actual operating cutoffs came from the other images in each lot.

The calculation optimizes pixel recall over random mixtures of these policies, including the empty decision. It cannot vary the threshold independently for every photograph or change scores, prompts or network weights. In the comparison with equal freedom we also optimize thresholds on the single R field. The optimal values can be fractional. They are descriptive limits for this family of threshold rules. They do not measure false-region counts and cannot be used to set field cutoffs without labels.

| Permitted choice | Crack-Seg | Liu | Equally weighted mean |
|---|---:|---:|---:|
| One archive-wide mixture, four decoder fields | 81.3603 | 66.0573 | 73.7088 |
| Lot mixtures, each lot keeps its own FP budget | 81.3935 | 66.0916 | 73.7426 |
| Lot mixtures, free allocation, four decoder fields | 81.5448 | 66.3506 | 73.9477 |
| R, original operating decisions | 82.5146 | 67.2597 | 74.8871 |
| R, lot mixtures with the same free allocation | 82.7025 | 67.5645 | 75.1335 |

Values are percent recall averaged over three fits and three draws within each archive. The common average FPR was 0.36744%. The observed R field recovered 0.93940 percentage point more than the most flexible decoder comparison. Its smallest gap across 18 archive, fit and draw combinations was 0.39426 point. Giving the R field the same lot-wise optimization raised the mean gap to 1.18577 points. These are repeated comparisons on the same two archives.

In the separate laser test the corresponding three recalls were 2.3588%, 2.9881% and 3.0517%. Its prespecified four-part criterion still failed. The [full per-run output](threshold_budget28.csv) gives FPR, recall and paired differences in percentage points. `one` uses an archive-wide mixture, `matched` fixes each lot's budget and `free` keeps only the archive total fixed. `any4` allows all four decoder fields.

## Two calculations from the archived histograms

For a lot, each threshold yields a pair of false and true pixel counts. Maximize hits at a given false count on the upper concave envelope of these points. To allocate one archive budget over lots, collect the increasing-cost segments of all lot envelopes and spend the budget in decreasing order of additional hits per false pixel. Decreasing slopes within each lot preserve segment order. The last segment may be fractional.

An independent implementation scans the count tables directly. At any nonnegative price t the total hits under budget B cannot exceed

```text
t * B + sum over lots of max over allowed decisions (hits - t * false pixels).
```

It finds a price and two joint policies such that mixing the policies attains this bound at B, or a single policy already attains the bound. It uses integer cross products and rational interpolation. The two algorithms agreed within 1e-9 percentage point in all 54 checks (two fields or field sets, three archives, three fits and three draws). The envelope calculation also includes exhaustive tests on 80 pairs of small artificial lots.

## Run without a GPU

Use the [released RegionReviewReplay.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.2.0) after running [its verifier](README.md#cpu-replay-from-the-released-numbers). Run the following commands here with Python 3.12 and NumPy 2.x. Set RUN_REPLAY to the extracted RegionReviewReplay/region_review directory.

```sh
python -B threshold_oracle28.py "$RUN_REPLAY/num28" "$RUN_REPLAY/expected/test28.json" oracle28.json
python -B threshold_certificate28.py "$RUN_REPLAY/num28" oracle28.json certificate28.json
```

The first file gives the three comparisons and their per-run values. The second provides rational slopes, bracketing policies, matched budgets and attained upper bounds for the free-allocation checks.
