# Same checks, frozen weights and empirical decision thresholds

This retrospective analysis compares a source-tuned SAM 2 decoder with the same decoder plus a learned point update. Each pair uses identical photos and replies. It tests recall at matched pixel false-positive rates, actual operating cutoffs, review lists and error in the estimated missed area. Point replies come from existing masks. These comparisons add no independent survey or field inspection.

## Run on a CPU

Download [PairedReplay.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/point-checks-v1.1.0/PairedReplay.zip) and extract it in its own folder. The archive includes the code in this directory, a checksum inventory and the numerical inputs. Use Python 3.12 with NumPy 2.x. A single command verifies the inputs, repeats all CPU calculations and compares them with the recorded results.

```sh
python -B verify.py
```

To run individual checks, choose the corresponding command below.

```sh
python -B replay.py --quick
python -B replay.py
python -B equal_lists.py
python -B matched_regions.py
python -B operating.py
python -B queue_scores.py
python -B audit_replay.py
```

The first command checks input hashes and regenerates point estimates. The second adds 5,000 paired lot resamples per survey. These commands write files to a directory named `recalculated` in the current folder. The optional argument `--out DIRECTORY` selects another output directory for numerical summaries. `operating.py` performs a synthetic self-check in memory. Outputs are `results.json`, `means.csv` and `thresholds.csv`. The quick run adds a suffix. CSV columns for interval limits are blank when only point estimates were computed.

The original source code and released states are available in the [versioned study](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.0.0). This analysis is separate from that tag. It retains the two original primary contrasts and the original fixed-count follow-up. None of the existing external results have been replaced.

## What was compared

* **first** uses the first independent Bernoulli draw with 128 expected checks per photograph. All 405,230 replies from 3,165 photographs were reused at the same locations. The number of checks on an image ranged from 92 to 169. Sites mapped to the original label-free 128 groups for that image. Groups can be empty or include several checks. For the query group, the corresponding mask excludes its block and the correction excludes all checks of the group.
* **fixed** uses the same 3,165 photographs with exactly one check per group, 128 in total. The photograph count remains 3,165.
* **later** uses the later 2,667 photographs with exactly 128 checks. The originally specified contrast was return versus omit. The added threshold analyses on these photographs are retrospective.

Within each design, each pair receives identical images, detector logits, point locations and binary replies. The three fits are indexed 0, 1 and 2. **all** passes every reply to the source-tuned SAM 2.1 Hiera Small single-mask decoder. It uses one mask for prediction. **eight** uses the eight masks without a point update. **return** restores all permitted evidence through a 5,917-parameter correction trained on top of the frozen tuned decoder. **omit** uses a matched refit without those additional replies. **drop** suppresses them only during inference. **single** omits each of 128 groups separately. **area** uses the return scores and adds a ninth mask to set the cutoff using other photographs only. It uses the number of unchecked pixels marked by all at zero logit in those other photographs, with ties resolved in favor of a smaller marked area. No new point replies are required.

## Read the results

R1 and P1 are recall and precision at 1% background false-positive rate. R05 and R2 refer to 0.5% and 2%. Ties enter proportionately. AP is average precision. Recall, FPR, precision, Dice and spatial scores are evaluated at zero logit for all and return. For area they use a leave-one-photograph-out cutoff in the same lot. Scores are percentages, differences are percentage points. The difference key A-B always means A minus B. We average the three fitted results within a survey and then give the surveys equal weight. Neither overlapping surveys nor seeds are independent replications. Intervals for new comparisons are descriptive paired 95% percentile intervals conditional on these images, fits and point draws.

The within-photo calculations use a common 1% pixel false-positive rate in each image. The pooled form sums hits, the mean form weights each photo containing both classes equally. The provider test summaries only use the designated 97 DenseCrack and 66 fresh concrete test photographs already in this draw, including 45 fresh concrete photographs containing both classes. Leave-one-survey-out results remove each original survey in turn.

For a diagnostic upper bound, we give the source-tuned decoder label access to choose a mixture of any two thresholds separately for each survey and fit. The corrected ROC uses proportional score ties. The minimum across the full 0.5% to 2% interval considers every breakpoint, including left limits at jumps. The reported mean is the minimum of the average curve. A left limit can be an infimum. No threshold selected with reference labels is proposed for deployment.

For each full operating rule the five strict_both fields are the number of lots with strictly more hits and fewer false pixels after averaging fits, total lots, lots satisfying both in every fit, photographs satisfying both after averaging fits and total photographs. False components are eight-connected positive grid cells carrying unchecked area with no unchecked true positive. Counts use all sizes. Size sensitivity keeps groups of 1, 2, 3, 4, 16 or 64 cells and above in a hypothetical display. The recorded loss is the resulting decrease in recall. This does not change any scored map. Native clDice and BF1 compare centerline coverage and boundary matching, with checks removed after shape extraction. Neither measures inspection time.

## Secondary review-list diagnostics

The commands `equal_lists.py` and `matched_regions.py` compare lists of eight-connected positive components in area bands (1, 2, 3, 4–15, 16–63 and 64 or more grid cells). These diagnostics were designed after observing the increase in small false components. They use the same stored masks and do not modify the original audits. Ranking puts the largest band first, with uniformly random tie order. A fraction of a tied band applies equally to all of its counts and pixels. The resulting fractional counts are expectations over ties.

The equal-lists replay truncates each list to the length of the shorter list in each lot and fit, based on predictions alone. It also reports per-photograph matching and ceilings of five or six total proposals per photo averaged within lots. The matched-regions replay uses reference annotations to instead equate the expected number of entirely false components. This count is limited by both observed false totals and the ceiling of five or six per photograph in a lot. It also reports the largest common count without the ceiling. Initial bands with zero false components enter in full, even at zero budget. This comparison is retrospective and cannot set a threshold in service. These criteria differ from the one-to-one assignment in the earlier automatic experiment. The two files are `equal_lists.json` and `matched_regions.json`. The cap need not be attained. Each `list_size` and `false_regions` number is per photograph, with equal survey weights.

## Audit the inputs

Each survey NPZ contains anonymous lot indices, unchecked positives and negatives, prediction counts, component-size counts, observed cutoffs and other-photograph marked areas. The three score arms have counts per photo, fit and method in the order of true-positive pixels, false-positive pixels, false components and total components. Size bins contain counts for 1, 2, 3, 4–15, 16–63 and at least 64 cells. The per-bin fields count components, false components, hits, false pixels and false pixels in entirely false components. Original-draw geometry contains the eight counts returned by `point_checks.scores.geometry`. A single histogram stores both classes in descending order of the 65,536 signed score bins, plus lot totals and lot-specific slices spanning all 1% crossings. Each bootstrap replicate recomputes the crossing from the counts.

## Optional training reconstruction

The numerical replay does not load network weights. For a training reconstruction, use the released [point-check instructions](https://github.com/YuyangBaoo/CF-CrackSynth/tree/point-checks-v1.0.0/point_checks) to prepare the six source collections, fixed detector outputs, point bank and provider checkpoint. `refit.sh` records the fitting commands for that environment. It is independent of the CPU replay. Its three inputs are BANK (an existing source bank), SAM (a checkpoint file) and DEST (a new writable path). It requires a compatible CUDA environment. Running the replay does not start any training. The archived results use the supplied fitted states. Refit commands have been checked against the source interfaces, without rerunning training to obtain a new result.

The 912 source photographs were sampled at expected counts of 32, 64 and 128 with three draws each. Training used original masks, dilation by one or two cells or erosion by one cell with probabilities 0.65, 0.20, 0.10 and 0.05. The single-mask SAM decoder used the mean of the fixed detector logits plus all signed points. The image and prompt encoders stayed frozen. Only supported decoder parameters were updated. The mask loss was binary cross-entropy plus 0.20 times one minus soft Dice on unchecked pixels. The point losses used query weights proportional to (1-p) divided by the square root of p and a Dice coefficient of 0.15. Source masks held back half or a quarter of the replies for training the conditional update. At evaluation eight blocks partitioned 128 groups by remainder modulo eight. Each fixed-count block therefore used 112 replies for its mask, with 15 additional replies available to the point branch.

All five fitting procedures used AdamW with cosine decay and gradient clipping at 1.5. The decoder used 8,000 updates of eight samples with learning rate 0.0001 to 0.000005 and weight decay 0.02. Both conditional fits added 2,300 updates of 16 samples at 0.003 to 0.00015 and weight decay 0.04. The additional parameters and updates are incremental. The decoder and the correction do not have the same computation cost. Exact weights and corresponding source metadata hashes, hyperparameters, sampling streams and software versions are listed in `model_parameters.csv` and `model_parameters.json`. Rebuilding a network with the same settings does not guarantee a byte-identical state on different libraries.

The numerical replay starts from derived measurements. Recreating raw image inference requires the original data and licensed provider weights. The first-draw and cross-photo inference extensions are separate from the versioned release.

## Review order for fragmented predictions

The operational reference is the **all** map. The second map **area** uses a cutoff obtained on other photos. The ninth decode used for this operating rule already produces the first map. For a display-only diagnostic, form eight-connected components separately on each map, omitting grid cells with no unchecked pixels. A component belongs in the first queue if at least one of its cells is also marked in the other map. Preserve the entire component and never join separate regions. All other components move to the second queue. Every prediction remains in the full maps. The rule uses no unqueried labels, size cutoff or dilation. Decisions were recorded before scoring this comparison.

In `queue_scores.json`, `decoder_first` and `update_first` apply that rule to **all** and **area**, respectively. `decoder_rest` and `update_rest` are the remaining components. Each queue uses the original denominators for recall and FPR. `false_regions` and `list_size` are the wholly false and total numbers of displayed components per photograph. TP and FP with suffix 1e4 are per 10,000 unchecked pixels. A list's recall is the fraction of all unchecked reference crack pixels visible in that list, counting only the marked pixels. Do not transfer the map's unbiasedness claim to the review queue. First-queue comparisons use the same rule in both directions. Counts cannot establish measured operator time.

## Implementation details

`operating.py` contains NumPy implementations of the other-photo cutoff and the two queues, with an independent flood-fill check on synthetic inputs. `model_update.py` contains the additional first-draw inference kernels and batch wrapper. It requires the versioned study's `point_checks` modules and GPU dependencies, prepared images, point locations, their replies, the detector priors, group layout, tuned decoder and conditional weights. No additional training or raw-image inference runs during numeric replay. Each survey count file stores review counts in a tensor shaped (3 fits, photographs, 4 outputs, 4 counts). The outputs are all, area, decoder_first and update_first. The counts are TP, FP, wholly false components, total components.

For the first draw the eight native shape entries for each method and fit are two centerline fractions (each stored as numerator and denominator), followed by two contour match fractions in the same order. Sum counts for each survey before taking the harmonic mean of the directional rates. Native reference files remain with their providers.

## Error of estimates for complete maps

Run `python -B audit_replay.py` to reconstruct the missed-pixel audit from the numerical records. `audit_all` is stored only for the original first draw, where additional withdrawals were computed one prompt at a time. `audit_return` and `audit_area` evaluate the eight-mask update at zero logit and with its other-photo cutoff. These arrays hold per-photo miss estimates. For the later surveys the recorded residual and actual missed count recover the zero-cutoff estimate. A positive error means that the estimate exceeded the measured missed count. For each fitted state, sum errors over photographs within the original lot. Scale by 10,000 divided by the lot's total native pixels for the Bernoulli design and by its unchecked native pixels for the fixed-count designs. Then take the mean absolute error across lots and average over fits and surveys. The two scales correspond to the original evaluation protocols. These values apply only to their associated maps. They do not compare estimators on the same map. They do not apply to reordered review queues.
