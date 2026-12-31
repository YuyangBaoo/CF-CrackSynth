# What changes when two crack scores are linked?

This directory contains retrospective diagnostics on [existing fits](../CURRENT.md). The [original protocol](../registration/PROTOCOL.md) specifies the comparisons of Paired with Direct and Shuffled. It also specifies Confidence as a secondary control. The conjunction of two wins, the gradient analysis and the continuous sweep below were added after inspection of the results. They do not change a model, the original criteria or a test decision.

## Check the numerical records

Run from the root of this checkout with assertions enabled, Python 3.11 or newer, NumPy and SciPy.

```sh
python -B study/control_checks/verify_controls.py
```

The short check takes no arguments. It verifies the file hashes, regenerates four tables using the original data in this checkout, checks all 30 frozen-state identifiers, recomputes the gradient summaries and the six arrows, and tests the allowance sweep against a separate implementation with rational numbers. No images, GPU or network are needed. The aggregate checks do not rerun neural inference.

For the archived photo draws and restricted score levels, download [survey_scores.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/transfer-evidence-v2.0.6/survey_scores.zip) and [restricted15.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/survey-verification-v2.0.5/restricted15.zip) into DIRECTORY. Leave both zipped. The longer check verifies their digests against [archives.csv](../archives.csv) and recalculates the three remaining resampling and interval files. It takes several minutes on a CPU. The optional drawing command also requires the packages and fonts listed in the [figure guide](../plates/README.md).

```sh
python -B study/control_checks/verify_controls.py --archives DIRECTORY
python -B study/control_checks/sweep_chart.py --archives DIRECTORY --out FIGURES
```

## Compare a fit with two controls

Direct (D) treats the inserted cores as the full masks. Confidence (C) uses the same two edits and the same outside mask as Paired (P). Its two losses depend on the scores from each view separately. Shuffled (S) reassigns the second score within an image and insertion status.

- [Matched results](results/matched.csv) give recall in percent at a 1% pixel false-positive rate. PD, PC, CD and PS are differences in percentage points. The same five sources and three starts per source recur across collections. A count of wins over 30 model–survey combinations is descriptive. These comparisons reuse both models and surveys.
- [Additional comparisons](results/settings.csv) include the two other false-positive rates, one-source deletions and metrics with different denominators. The row named equal-survey average averages the two primary surveys before comparing each of the 15 starts. The [historical transfers](results/earlier.csv) were already examined. Pavement masks can include noncrack distress.
- [Photograph resamples](results/photographs.json) use the archived draws with refitted cutoffs. On the two primary surveys P beat D in 14 cases, all of which trailed C. P beat both in 0 of 30 observed cases. The central 95% range was 0–2 when resampling photographs. In the source, seed and image analysis all three 97.5% intervals for PD, PS and PC include zero. The identity PD = CD + PC is arithmetic. It cannot identify the effect of any one penalty.
- [Restricted decisions](results/paired_checks.csv) align the two sets of [recorded comparisons](../audit_decisions/) for CTCD and SZCrack. Each count of requested pixels includes the same Paired prefix. Subtracting it once from the sum gives an upper bound on the union. The bound measures area. It cannot estimate a person's review time.
- [Repeat draws](results/repeat_checks.csv) weight every possible sampled negative count under the full-label prevalence. The comparison logic uses only the sampled count and previously queried prefixes. With 2,048 draws, the chance of resolving all 15 Paired versus Direct signs correctly was 67.43% on SZCrack. Ruling out a win over both controls is easier because a single loss suffices. The new conjunction must not replace the original endpoint.

## Check the whole range from 0.5% to 1% FPR

If the true background count lies between L and R, the common false-positive budget lies between 0.005L and 0.01R. The original queried prefixes cover that range. Given the budget, compare Paired hits to the larger of the two control hit counts. All recalls share a denominator. Within a score tie, linear interpolation makes each hit count affine in the budget. The maximum difference against the better control is reached or approached at a boundary, a jump or an intersection of the two controls. [The implementation](allowance_sweep.py) checks the union of all score breakpoints, both one-sided limits and any control crossing.

The column restricted_upper_hits in [the sweep](results/allowance.csv) uses a further conservative calculation. On each open segment, take the larger endpoint difference against each control, then the smaller of these two upper bounds. Check the final endpoint separately. A negative maximum of these bounds excludes any joint gain throughout the interval, conditional on the sampled count interval covering the actual count. This step uses only already queried information. In this record the upper bounds used for exclusion are at least 165 hits below zero. [Boundary and random tests](test_sweep.py) include a zero-cost jump at the last budget and a gain missed at both endpoints.

Columns beginning full, PD, PC and joint, and winning_fraction, use the true background count for retrospective verification. The last column measures the fraction of the FPR interval with a strict joint win. It has no interpretation as a probability on future surveys. Of 30 comparisons, 27 were excluded and three on CTCD had strictly positive joint margins somewhere inside. Even the largest full-data margin was only 0.518 point. Nothing here extends beyond the original prefixes above 1% FPR. No threshold was selected.

## Check the training signal

[Figure 2](../plates/README.md) uses a deliberately discordant crack pixel from CFD 094. Run `python -B study/control_checks/pixel_example.py` to calculate both scores, both direction thresholds and the six one-pair descent directions using central differences. This calculation has one pair in its batch. The actual normalization couples sites within a batch, so a change of batch can alter the thresholds.

[direction.py](direction.py) checks the analytic logit derivatives against automatic differentiation for both losses on exactly the same frozen predictions. For an untouched site, write s = pq + (1 − p)(1 − q), n for the number of untouched sites in the batch, J for the pair count, and kA = 0.27 n (tA + ε) / (J bA²), where bA is the first overlap denominator. Define kB likewise. The derivative of Paired with respect to the first logit, multiplied by n / [p(1 − p)], is (1 − 2q)/s + kA(1 − q) − kB q. Its descent sign is positive if q exceeds (1 + kA s) / [2 + (kA + kB)s]. For Confidence the sign is positive if p exceeds 0.5. The formula describes the output loss. A shared-weight optimizer can move the actual logits differently.

[State records](results/probe_states.csv) include tensor hashes, CPU input signatures, batch counts and maximum absolute derivative discrepancies. [Counts](results/gradients.csv) give the pooled first 64 pairs for each of 15 starts before and after fitting. All 64 carrier photographs recur across starts. Each site means one aligned pair of scores. The symbol all denotes the region outside both cores and clear also excludes both nonzero rendering bands. Existing annotations define crack and sound after scoring. No provider labels enter a derivative. [The summary](results/probe_report.json) pools these occurrences, reports the range over starts and separates sign changes from gradient magnitudes. Its change_any count uses at least one strict sign reversal relative to Confidence. Its pair_both_down count asks a different question and can overlap change_any. The relative L1 value divides the total absolute gradient difference by the total absolute Paired gradient.

### Optional frozen-state replay with licensed inputs

Use a separate prepared workspace, following the [source restoration guide](../records/RESTORE.md) for the real-source states in A and the [registered input guide](../registration/README.md) for dev. Keep all code directories on PYTHONPATH as in that guide. Run from the working subdirectory containing dev, one level below the parent of A, and set CHECKS to the absolute path of study/control_checks. Use the official TUT training archive with [prepare_carriers.py](../carrier_tests/prepare_carriers.py). The 64 carrier identifiers, image digest and 127,397 reference pixels are checked before use.

In the [original model archives](../archives.csv), common_0.zip through common_4.zip contain the matching fit records and final state files. Place the five ZIPs in DIRECTORY. The preparation command verifies each digest and copies just the Paired records into common/fit and their weights into frozen. Use --verify-only in place of --workspace . for a read-only check. The initial state must be available at ../A/SOURCE/SEED/anchor.pt. There is no need to train again. The script verifies each loaded tensor against the corresponding record.

```sh
python -B "$CHECKS/prepare_states.py" --archives DIRECTORY --workspace .
python -B "$CHECKS/../carrier_tests/prepare_carriers.py" TUT_ARCHIVE
python -B "$CHECKS/probe_cpu.py" pilot --pilot
python -B "$CHECKS/probe_cpu.py" frozen_records
python -B "$CHECKS/count_signs.py" --input frozen_records --out recalculated
```

Use separate output directories for the one-batch pilot and the full check. The recorded CPU execution used Python 3.12.3, PyTorch 2.8.0, SciPy 1.16.3, scikit-image 0.25.2 and NumPy 2.3.2. The renderer replays the first carrier pass using the original random streams. Rounding and numerical kernels can differ by platform. This retrospective diagnostic holds the states fixed and reuses training photographs. It provides no new validation data.
