# Numerical records and worked examples

Use the [release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.0.0) and [integrity list](artifacts.sha256). All paths below the numerical archive are relative to its root. An unmodified archive has 2,632 data members plus the SHA256SUMS index. Use [replay.py](replay.py) for a separate implementation of the main resampling calculation and [the rebuild guide](REBUILD.md) for provider-level reconstruction.

## What was fixed when

- The [first plan](https://github.com/YuyangBaoo/CF-CrackSynth/tree/0b7b3845f8544ac6a26b66aaea36ca04e08d2d4a/point_checks) fixes the main tests and states. [Additional comparisons](ADDITIONAL.md), [fixed counts](FIXED.md) and [prompt decoders](DECODER.md) extend the questions. The [first prediction receipt](seals/predictions.json) preceded dense scoring. Direct, individual withdrawals from the two large comparators and simulated prioritization were subsequent diagnostics.
- The [shared-mask plan](https://github.com/YuyangBaoo/CF-CrackSynth/tree/fe1884eeae7202193495567872659c1cd56f3c52/point_checks) followed inspection of the first results. It specifies the three new collections, fitted-state digests and the return vs omit comparison. See [input selection](ROUTING_INPUTS.md) and [the prediction receipt](https://github.com/YuyangBaoo/CF-CrackSynth/tree/ba69718e125cd6a0eb9b8cc3504afbf2273fc872/point_checks/seals). [A scorer fix](https://github.com/YuyangBaoo/CF-CrackSynth/commit/01c87c580e1da021ce18bd7160d88a4009deb0f9) stops the first block histogram overwriting an argument used on subsequent blocks. The scorer was run again from the beginning with unchanged maps.
- [Answer assignment and mask budgets](MECHANISM.md) were studied on the same surveys after seeing the results. The assignment model has its own archive. The eight-mask model remains unchanged.

## Where each number comes from

The CSV files listed below are in `statistics/reports/`. The code recomputes crossings from histogram counts within a collection, then averages the fitted runs and repeated lists of checks. Equal means give each collection equal weight. R1 and P1 use 1% of all background pixels as the false-positive budget. A unit of 0.01 in the rate columns corresponds to one percentage point. The audit concerns a fixed zero-logit cutoff. Exclude only the checked native pixels unless measuring the additional distance control.

| Question | Records | Program |
|---|---|---|
| Original 20 transfers | [Starting states and matched controls](../study/records/analysis/), [file identities](../study/records/catalog/CPENG9187-INDEX.csv) | [Original study](../study/CURRENT.md) |
| Main map and audit comparisons | summary_maps.csv, summary_estimates.csv, contrasts.csv | [summarize](summarize.py) |
| Same draw and spatial checks | common_maps.csv, summary_geometry.csv, summary_geometry_far.csv, summary_within.csv | [spatial](spatial.py), [within](within.py) |
| Additional resolutions | merged_maps.csv, merged_estimates.csv | [merge_resolution](merge_resolution.py) |
| Fixed sample count | summary_fixed_maps.csv, summary_fixed_estimates.csv | [quota_eval](quota_eval.py) |
| Native-pixel identity and full decoder withdrawals | native_check.csv, single_deletions.csv, single_comparisons.csv | [direct enumeration](direct_pixels.py), [verification](compare_pixels.py), [withdrawal](withdrawal.py) |
| Which lots should be checked again? | priorities.csv, priorities_all.csv | [prioritize](prioritize.py) |
| Shared masks | routing_summary.csv, routing_contrasts.csv, routing_shape.csv | [paired contrasts](route_report.py), [shape](route_shape.py) |
| Control for class frequency and number of masks | mechanism.csv, mechanism_contrasts.csv | [factorial comparisons](mechanism_report.py) |

`statistics/survey/` and `statistics/resolution/` hold the per-collection statistics for the first evaluation. `statistics/routing/` and `statistics/mechanism/` contain additional support counts, score histograms and lot totals per arm. `statistics/simulation/` contains the development draws and summaries. `independent_replay/` and `withdrawal/` retain the checks of pixel counting and recomputation. The main audit errors are per 10,000 total native pixels in a lot. The routing errors are per 10,000 unchecked pixels. Positive changes in recall and reductions in error favor the stated method. Signed estimation errors are estimates minus actual misses.

Histograms and fixed measurements support numerical comparisons. Pixel-level predictions, private inspection ledgers, original photographs and annotations remain outside this release. To extract shapes, recheck a screen or regenerate a map, obtain the corresponding provider data and run [the image workflow](REBUILD.md).

## Reconstructing case studies

[Worked masonry example](FIELD.md#reproduce-the-worked-example) follows each contribution to one site and then shows a separate exact-count draw on the same input. For the two comparison photographs see examples.csv and [the selection program](examples.py). These use the first fit and first common draw. The chosen examples are the middle positive Dice change on AfriCrack and the middle negative change on fresh concrete. The [lot report](lot_misses.py) records the estimates with and without self-use. The [earlier analysis](../study/CURRENT.md) covers the original screening problem. Each provider retains its own terms.
