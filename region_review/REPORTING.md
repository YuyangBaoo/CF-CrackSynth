# What each comparison supports

## Order of analysis

[The previous, incomplete comparison](../common_mask/PROSPECTIVE.md) was retained. The new intervention, archives, controls, endpoints and joint criterion appear in [the dated plan](https://github.com/YuyangBaoo/CF-CrackSynth/blob/c75e2bb50ca971d43fa0b3594537191dccc1fba0/region_review/FOLLOWUP.md). The separately dated [input ledger](INDEX.md), [marginal comparison](MARGINS.md), [teacher screen](SCREEN.md), [source refit](FREQUENCY.md) and [pre-score record](https://github.com/YuyangBaoo/CF-CrackSynth/blob/b08b1552d6f13b723bf34ba5a1933a8804079456/region_review/LOCK.md) document that sequence. These are author records. All checks in the study are simulated from released annotations.

One reporting correction followed scoring. A bootstrap resample of the four laser sections can give no predictions in an arm. Precision then has a zero denominator. The initial JSON writer rejected the resulting nonfinite secondary statistic. In results28.py and frequency_results28.py an interval for such a precision difference is left undefined (null) and its frequency is recorded. This affected 313 of 5,000 resamples for the combined draws on the laser panel and 17 for the first-draw refit comparison. We retained the draws and the observed precision. No four-part endpoint, input, model, cutoff, resample or inclusion decision changed. No resample of either photographic archive required a redraw for missing classes.

## Differences on the two photographic archives

All effects are full procedure minus comparator. Each row gives the effect and its central paired 97.5% interval based on 5,000 whole-lot resamples. Percentage differences use percentage points.

| Endpoint | D, direct source-tuned decoder | S, same rule on the decoder |
|---|---:|---:|
| Recall at 1% pixel FPR | +1.036 [0.886, 1.243] | +0.993 [0.848, 1.195] |
| Operating recall | +0.674 [0.595, 0.780] | +0.664 [0.586, 0.768] |
| Background FPR | −0.01484 [−0.01653, −0.01329] | −0.01466 [−0.01634, −0.01314] |
| Wholly false regions per photograph | −1.139 [−1.326, −0.972] | −0.374 [−0.448, −0.309] |

All eight conditions held for the prespecified mean, separately for each photographic archive and under the two coarser regroupings. Archive, fit, draw, family, and grouping comparisons are descriptive. A fit is one of the three fixed source fits. We did not resample these as independent field observations. The laser panel by itself failed the joint criterion. Its operating recall was 2.99% and the FPR change against D was −0.00394 points [−0.0048, +0.0008]. The two photographic archives have equal weight regardless of their number of images.

### Score separation, operating decisions and review load

The zero-logit cutoffs, the fixed 1% crossing and the peer-area operating rule answer distinct questions. At zero, recall rose to 75.56% and background FPR rose to 0.3868%, versus 74.21% and 0.3823% for D. Matching marked area using other photographs in the lot brought the FPR down to 0.3674% at 74.89% recall. Actual marked area was 2.0365% versus D's 2.0357%. At exactly 1% FPR the updated score recovered more cracks. Over 0.5–2% FPR its empirical ROC exceeded the upper hull of threshold mixtures for D and S in all 18 archive × fit × draw comparisons. The smallest individual separations were 0.492 and 0.443 points respectively. This is a descriptive comparison of the saved curves.

The count of wholly false regions fell most for small components. After removing all components with fewer than four grid cells from each list, the difference against D was −0.0475 [−0.0720, −0.0249] per photograph. A one-pixel overlap can remove an item from the wholly false count. On draw 0 the below-50%-contact count fell from 2.515 to 1.280 and the recall of one-to-one trace matches rose from 70.67% to 72.38%. See [the matching definition](../common_mask/CONTACT.md).

A smaller list is part of the operating result. At equal total list size, prioritizing larger size bands within lot and sharing the last band proportionally, R had +0.762 recall points and +0.0374 false items per photograph relative to D. At equal false counts (the smaller of the two totals in each lot, capped at five per image on average), the recall difference was +0.744 points and the FPR difference was −0.0118 points. The latter calculation needs dense references. Neither comparison sets the deployment cutoff.

### Which component made the difference?

A common uniform charge of 1 produced 0.771 false regions per photograph on the updated field and 0.945 on the decoder. With each of the four rules held the same on both fields, the point update improved operating recall by 0.655–0.664 points. The reference-dependent rule is optimal for the stated worst-case objective. It did not minimize the observed number of false alarms. At the frozen R cutoff, a volume ranking with the same number of marginal regions in each lot had similar false counts (R minus ranking +0.00183 [−0.00132, +0.00502]) and slightly higher recall. See exchange28.json. Do not attribute the score gains to that rule.

In an independent source refit, replacing explicit assignments by expected sign counts in the update kept the same data, size (5,917 parameters), training steps and decoder inputs. On the first draw the correctly assigned version improved recall at 1% background FPR by 1.138 points and removed 0.217 wholly false regions per photograph relative to this refit. A second diagnostic applies all five early background screens. Together they accepted 9.53% of unchecked crack pixels as background. On this stratum D and R recovered 26.14% and 26.90%. Overall improvement does not imply recovery of most hard misses.

### What the audit estimates

At the first draw R had 59.08 missed crack pixels per 10,000 native pixels, averaged by lot, fit and archive. Reusing each checked decision underestimated misses by 22.13, compared with 0.80 after withdrawal. Mean absolute errors were 22.38 and 6.27. For the change from D to R, the reference gain was 1.584, compared with 1.637 by withdrawal and 12.655 by reuse. The lot-level gain error was 1.595 by withdrawal, 1.599 by a constant zero forecast and 11.204 by reuse. The benefit of withdrawal is clearer for the aggregate change and remaining misses than for the change in a single lot. The per-lot signs in final_audit28.json are ordered true positive, false negative, false positive, true negative for the event that the change both recovers crack pixels and reduces marked background. Against D, 121 of 125 lots met both conditions. The withdrawal estimate identified 106 of those 121 and flagged none of the other four. At image level it flagged 519 false improvements. No connected count or time estimate follows from the pixel identity.

### Checks added after the outcomes were known

The two scripts below extend the numerical replay without changing the decision or method. With RUN_REPLAY set to the extracted RegionReviewReplay/region_review directory, run from this directory of the source tree.

```bash
python -B paired_ablation28.py "$RUN_REPLAY/num28" "$RUN_REPLAY/expected/test28.json" paired.json
python -B scale_audit28.py "$RUN_REPLAY/num28" "$RUN_REPLAY/expected/final_audit28.json" scale.json
```

The first script holds selection identical within each pair and tabulates all recorded area bands, with the original bootstrap weights. Its best_each_metric row allows a different decoder rule for each metric, fit, draw, archive and resample. The second uses every possible subset of m observed lots within an archive in expectation. For the mean error of a uniformly drawn subset its mean square is the squared full-archive mean error plus (1/m − 1/L) times the sample variance over the L lots. We average those mean squares over fits and archives before taking a square root. At m = 1, 4, 16, the error for the gain over D was 2.38, 1.20, 0.61 by withdrawal and 1.93, 1.75, 1.70 by predicting no change. These are descriptive finite-sample calculations, conditional on the observed lots. They do not establish a sample size requirement for another site.
