# Would a fresh sample change the decision?

This is a retrospective diagnostic of the [completed partial-label study](audit_results/). It uses the negative totals from full scoring and keeps the images, labels, score maps and rankings fixed. It was added after the registered decisions and never feeds model selection, sample acquisition or cutoff choice.

## Replay

In the [numerical environment](CURRENT.md), obtain just [restricted15.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/survey-verification-v2.0.5/restricted15.zip). Run from a full checkout with assertions enabled.

```sh
python -B study/test_probe_stability.py
python -B study/probe_stability.py restricted15.zip
```

The [first script](test_probe_stability.py) checks 3,000 intervals on small tied rankings and all 30,976 ordered draw pairs in a second example. The [second](probe_stability.py) verifies the ZIP, reconstructs all 180 contrasts at their full counts, enumerates possible sample counts and compares its summaries to [redraws.csv](redraws.csv). It may take several minutes. Use `--primary` for the 30 primary contrasts or `--output new.csv` to write a new file.

## What is random?

Let N be valid pixel area and B its full negative count. For m independent uniform draws with replacement, the number k of sampled negatives has a binomial distribution with parameters m and B/N. One k serves every comparison on a survey. We compute a joint event for each k and then sum the binomial masses. Multiplying probabilities across models would ignore that shared sample. The program enumerates k from 0 through m for m = 128, 512, 2,048 and 8,192. Probabilities use floating-point arithmetic. Very small numbers can round to zero.

## Equal numbers of decisions

For this comparison every rule receives exactly the ranked counts and the sampled negative count. It ignores the locations of the sampled addresses when tightening the feasible interval. This fixed-prefix calculation depends only on k and is distinct from the original recorded draw, which also used newly exposed cell counts.

1. For each pair, the two ranked prefixes identify n negatives and p positives after overlap removal. Start with the possible background counts from max(1, n) to min(N − 1, N − p). Intersect with the outward-rounded 97.5% Clopper–Pearson limits for k. Evaluate the shared-count gain over the intersection using the [original change points and tie convention](audit_protocol/rank_envelope.py). Answer only if the entire gain interval is strictly on one side of zero. An empty intersection also defers.
2. For the point rule, round Nk/m to an integer (ties to even), then clip it to the possible counts before the confidence interval. Evaluate the difference at this count. If the estimate is exactly zero, retain the second model.
3. For the matched rule, take the absolute estimated gain in percentage points, rounded to ten decimal places. For each k and family, retain exactly as many comparisons as step 1 answered, largest magnitude first. Break equal magnitudes in ascending match and contrast-name order. No complete-mask outcomes determine this order. This is a controlled comparison of which calls to withhold. The matched rule is given the answer count of step 1.

In the table, *risk* is the probability that one or more issued directions is wrong in a family. Deferrals are counted separately from errors. The mean number of answers is the same for the matched and bounded rules. Only the point rule must answer every comparison. The 15 primary pairs are included in the family of 90. The two families are overlapping analyses.

| Survey | Pairs | Mean answers | All correct with bounds (%) | Point risk (%) | Matched risk (%) | Bound risk (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CTCD | 15 | 15.00 | >99.99 | <0.001 | <0.001 | <0.001 |
| SZCrack | 15 | 14.67 | 67.43 | 0.169 | 0.0022 | <0.001 |
| CTCD | 90 | 89.08 | 7.79 | 1.216 | <0.001 | <0.001 |
| SZCrack | 90 | 88.77 | 0.00 | 18.651 | 4.578 | 0.067 |

For 2,048 draws on SZCrack, the full Paired minus Direct difference for match 1_0 was −0.09775 point. The actual sample contained 2,005 negatives and its restricted interval was −0.27522 to −0.02415. Many other draws leave this comparison unresolved. The possibility of deferring matters even though the original sample correctly resolved all 15. The two selective controls have very small error probabilities on CTCD. Differences on SZCrack need not recur on another population.

## Allowing the newly exposed cells to constrain the count

The original decision program also tightens the possible total by every distinct revealed cell. A k alone cannot generally identify which cells overlap the ranked prefixes. We therefore bracket decisions for every possible overlap pattern.

If each score cell contains at most a pixels, the new sample can add at most m(a − 1) + k negatives and ma − k positives. The true feasible interval is contained in the prefix-only interval. It contains the interval from min(B, n + m(a − 1) + k) to max(B, N − p − ma + k), restricted to 1 through N − 1. Intersect both with the same confidence limits. Whenever the inner set is nonempty, a strict sign throughout the outer set certifies that sign for any overlap. A conflicting point in the inner set rules the sign out. When the inner set is empty the upper bound allows uncertainty. We also bracket every possible clipped point estimate.

To check many intervals, the code indexes score changes on both rankings. Between consecutive changes, hit differences are affine and recall has the same sign. The lower checks allow two millionths of a hit for outward rounding of the two interpolations. Ambiguous endpoint signs in the fixed-prefix calculation use the original bounds routine. The separate tests enumerate integer totals and compare the result.

## Columns

- `fixed_*` fields describe the equal-information, fixed-prefix calculation. `fixed_expected_answers` and `fixed_expected_correct` are counts. `fixed_all_correct` requires a correct decision for every pair. `fixed_any_wrong`, `fixed_point_any_wrong` and `fixed_matched_any_wrong` are the three family risks. `fixed_any_zero_taken` records whether a matched answer uses an exact point tie.
- The other lower and upper columns bracket the original decision logic over possible overlap patterns. `mean_correct_*` is a count. `all_correct_*` requires every pair to be answered correctly. `any_wrong_*` counts an error anywhere. Point-rule upper bounds allow uncertain or tied outcomes to count as errors.
- `count_coverage` is the probability that the interval covers the true negative count. The joint columns additionally require all or at least 80% of pairs to be certified correctly. Probabilities in the CSV are fractions. These are repeated-sampling calculations for fixed inventories. They do not measure future-site performance or uncertainty from imperfect labels.
