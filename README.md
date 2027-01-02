# CF-CrackSynth

## Can the same checks improve the map and measure the remaining misses?

The [point-check method](region_review/) uses the same observations to correct a crack map and estimate the crack area it still misses. We simulated an average of 128 checks per photograph using published annotations for 3,930 photographs from two archives.

- **Detection.** At a 1% pixel false-positive rate, recall rose from 85.47% with a fine-tuned SAM 2 decoder to 86.50% with the update. Applying the same region selection to both methods gave a gain of 0.993 percentage points.
- **False alarms.** At the default cutoff, the false-positive rate rose from 0.3823% to 0.3868%. With cutoffs set on other photographs in each lot, the update reached 74.89% recall at a 0.3674% false-positive rate. With the same region selection, wholly false regions fell from 1.252 to 0.878 per photograph.
- **Missed area.** On the first draw, withholding each confirmed crack point in turn reduced the mean absolute error from 22.38 to 6.27 missed crack pixels per 10,000 pixels (72%) compared with checking the map directly at those points.

[Download both CPU replays](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.2.0) · [Results and ablations](region_review/REPORTING.md) · [Test plan](region_review/FOLLOWUP.md) · [Earlier shared-mask test](common_mask/)

## Earlier point-check studies

**How much cracking remains undetected after an inspector has corrected the map?**

The [point-check study](point_checks/) uses each reply to correct other locations, then removes its contribution when assessing that reply. With exactly one check per group, a query can use every other group. The implementation shares eight prompt masks across 128 groups and restores the missing point inputs.

[Weights and numerical data](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.0.0) · [Audit a photograph](point_checks/FIELD.md) · [Rebuild the experiments](point_checks/REBUILD.md) · [Why groups matter](point_checks/THEORY.md)

On four primary surveys, recall at 1% pixel false-positive rate rose from 73.05% with a guided U-Net to 75.48% with the point network. Sharing checks reduced the mean absolute error in estimated misses by 30.6% compared with an equal split. On three further collections, the eight-mask update reached 77.69% recall versus 75.74% for 128 separate decodes. All replies were simulated from existing annotations.

To check the primary estimates and follow-up comparisons, save NumericalEvidence.zip at the repository root and run with Python and NumPy.

```bash
python -B -m point_checks.replay NumericalEvidence.zip --verify-all
```

### Same checks with a source-tuned SAM 2 decoder

The [paired replay](paired_replay/) compares the same tuned decoder with and without a learned eight-mask update. On the first point draw, recall at 1% pixel false-positive rate rose from 77.67% to 79.39%. At zero logit the update missed fewer crack pixels and marked less background on average. It also produced more small, wholly false regions. The replay includes operating cutoffs, review lists and estimates of missed area. It reuses the existing surveys and adds no independent test.

[Download the numerical replay](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.1.0) and extract it in a separate folder. From that folder run `python -B verify.py` with Python 3.12 and NumPy 2.x.

## Earlier study of synthetic insertions

**When does pairing synthetic cracks help, and can we tell whether to adopt the update before labeling a complete survey?**

A synthetic insertion identifies its own crack pixels. The same wall or road may already contain a crack. The study asks which labels two insertions determine, tests what the training loss adds, and compares two fixed detectors at the same pixel false-positive rate with partial reference labels.

[Study guide](study/CURRENT.md) · [Six figures from the earlier study](study/plates/) · [Split index](study/records/catalog/CPENG9187-INDEX.csv) · [Downloads and hashes](study/archives.csv) · [Earlier demonstration](LEGACY.md)

## Check the reported decisions

From a full checkout run the following with Python 3.11 or later. The first command uses only the standard library. For the second install NumPy, SciPy, Pillow and DuckDB. Neither downloads data, trains a network or requires a GPU.

```sh
python -B study/check_current.py
python -B study/check_current.py --numerical
```

The first command checks 13 sets of records, from the original splits and model identities to the released decisions and later full-mask comparisons. The second adds four tests, including independent arithmetic replay of the two field decisions and simulations with tied scores. The [guide](study/CURRENT.md) gives separate instructions to recompute the tables, verify model files and regenerate predictions with provider data.

## Run a model on one photograph

Download [common_0.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/registered-pairs-v2.0.0/common_0.zip). Follow the [CPU setup](study/CURRENT.md#try-a-model-with-a-single-archive) for the fitted network and the [Figure 5 comparison](study/CURRENT.md#recompute-the-examples-in-figure-5) for two real examples. From the root, with the ZIP and your own image, run

```sh
python -B study/predict.py common_0.zip --key 0_0_union --image example.jpg --out prediction.npz
```

The example writes a score grid and a mask at the source cutoff. It requires no training data. The survey comparisons below use a target false-positive allowance and need label information.

## What the experiments established

Recall here is the percentage of annotated crack area recovered at a matched 1% pixel false-positive rate. Differences are percentage points.

| Question | Finding | Record |
| --- | --- | --- |
| Did the earlier method pass its first independent test? | Both planned comparisons failed on 480 CiF photographs. The original target-tuned numbers are development results. | [First test](study/records/analysis/C/decision.csv) |
| Does pairing add to directly supervising the same insertions? | On bridge and masonry photographs Paired averaged 10.48% recall. It gained 1.011 points over Direct and 0.960 over Shuffled. Both lower limits exceeded zero. Only one estimate exceeded the one-point target. | [Protocol](study/registration/PROTOCOL.md) and [first field results](study/primary/) |
| Is prediction coupling necessary? | Independent confidence penalties outperformed Paired on average. Restoring all known training cracks reduced the paired advantage in 19 of 20 validation transfers. | [Matched label experiments](study/carrier_tests/) |
| Can one edit replace two? | On Concrete400 the single-edit method missed both performance criteria. Lower measured training cost did not compensate for that result. | [Follow-up](study/follow_result/) |
| Can a partial check detect a harmful update? | On 292 tunnel images and 1,407 bridge crops, the bounds resolved all 30 primary comparisons correctly, including 13 losses. Each comparison used at most 2.27% of the area. Every comparison touched every image. | [Decisions before full scoring](study/audit_decisions/) and [verification](study/audit_results/) |

A point estimate also recovered all 180 primary and secondary signs. The common-count method provides simultaneous bounds and can defer. It verified a direction in 178 comparisons and deferred in two. The comparisons reuse images and fitted models. The experiment simulated label requests from existing annotations. It measured area, with no timing of human work. Seven of 15 bridge-crop decisions reversed when the unit changed from pixels to review windows.

The [retrospective resampling check](study/REDRAWS.md) asks whether the original sample was unusually favorable. On the fixed bridge crops, the chance of correctly resolving all 15 primary comparisons on another draw was about 67%. For all 90 comparisons on these crops, the probability of any wrong sign was 4.58% when retaining the largest estimated differences and 0.067% with the bounds, at the same number of decisions. Both risks were below 0.001% on the tunnel images.

## Scope

The thresholds for ranking at 1% false positives use target labels. A cutoff chosen on a source and applied unchanged has its own results. A count of predicted pixels, a count of false regions and a count of empty review windows describe different costs. See the [transfer tables](study/evidence/) and [fixed-survey results](study/audit_results/) for the corresponding denominators.

The [earlier controlled study](study/README.md) retains the earlier experiment records, including the target-informed choices, the global rerun and the unsuccessful CiF decision. The [legacy tools](LEGACY.md) remain available for comparison.

## Data and rights

The repository includes author-written code, research measurements, checksums and reconstruction records. Obtain original photographs, annotations, CSF data and the independent U-MiT weights directly from their providers. See the [data guide](study/records/RESTORE.md) and [third-party notices](docs/THIRD_PARTY_NOTICES.md). The MIT license applies to the project code. Upstream materials retain their own conditions.
