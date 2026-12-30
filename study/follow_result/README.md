# Follow-up performance decision on Concrete400

**Neither performance requirement passed.** These are the first results of the single-view comparison on the [set of photographs fixed before inference](../follow_inputs). The [protocol](../one_view/ONE_PROTOCOL.md) specifies the contrasts and the tolerance. This result does not alter [the earlier paired experiment](../primary) or select another method. Its meaning is limited to these fitted models and observations.

| Method | Mean R1 (%) | Fits |
|---|---:|---:|
| Single | 38.183 | 15 |
| Direct-1 | 39.756 | 15 |
| Paired | 38.490 | 15 |

All 379 photographs were retained. All 10,000 joint draws were usable. Each draw resampled the photographs and recomputed the 1% FPR point separately for each model. R1 is the recall at that allowance, computed from native reference areas.

| Contrast | Difference in percentage points | Central 97.5% interval | Required lower limit | Positive fits |
|---|---:|---:|---:|---:|
| Single minus Direct-1 | −1.573 | −1.896 to −1.215 | Above zero | 4 of 15 |
| Single minus Paired | −0.306 | −0.513 to −0.103 | Above −0.500 | 6 of 15 |

The gain over Direct-1 also missed the one-point size objective. For the comparison with Paired, rounding the lower limit to one decimal place would obscure a failure. The point estimate is within the tolerance but the lower limit is outside. We therefore cannot infer preservation of recall. Neither a separate resource measurement nor the result on another panel can reverse these decisions.

## Scope of the result

Against Direct-1 all three schedule means were negative. Only one of the five source means favored Single. Removing each source in turn kept the difference negative. Resampling the five sources as well as the photographs widened the descriptive 95% interval to −3.013 to +0.414 points. This analysis uses five convenience sources. The registered intervals describe resampling of photographs for the specified models.

Of the 379 images, 69 had a larger recovered fraction with Single and 310 a smaller one after averaging the 15 results. Applying the [fixed selection rule](../one_view/one_support.py) gives image_283 for an increase and image_080 for a decrease. These are median cases within signs and do not estimate their frequency. See [the selected records](more/selected.json).

## Replay

In a clean clone with Python 3.11+ and NumPy installed, run

```
python -B study/follow_result/replay_one.py
```

This extracts the 45 individual score summaries, per-photograph count vectors and resamples into a temporary directory, compares them to the frozen identities, then regenerates the decision, estimates, source sensitivity and case selections. Script checks include the native-area totals and tie accounting. Images and training weights are unnecessary for this step. The archive contains neither. A post-processing replay is distinct from rerunning model inference.
