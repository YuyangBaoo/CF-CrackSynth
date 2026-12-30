# Cross-domain comparisons and controls

This folder contains numerical records for the repeated historical comparisons, matched false-alarm counts, two earlier field studies and their controls. The [paired training protocol](../registration/PROTOCOL.md), [field decision](../primary/README.md), [one-view protocol](../one_view/ONE_PROTOCOL.md) and [second decision](../follow_result/README.md) identify what was fixed and when. Later [label-restoration experiments](../carrier_tests) and [fixed-survey verification](../audit_results) have separate programs and releases. The latter exercise asks a different question and leaves both earlier decisions intact.

## How to check a claim

| Question | Files | Units and design |
| --- | --- | --- |
| Which historical transfers improved? | [Means](transfers/estimates.csv), [contrasts](transfers/contrasts.csv), [index](transfers/index.json), individual [runs](raw) | Fractions. Filter by scope all, source, target or direction. Intervals use resampled image families at fixed trained states. All 20 directions are retrospective. |
| How well does hard-negative training do at equal numbers of false regions? | [7,920 rows](regions/runs.csv), [summary](regions/summary.csv), [code](score_queues.py) | Per-start integer matching, retaining entire score ties. Use subset all and groups hard, direct, screen or four. Each group has its own common feasible count. Gains in pp are percentage points. |
| What happens on bridge, masonry, narrow cracks and LSU pavement? | [Field estimates](field/estimates.csv), [paired differences](field/paired.json), [runs](field/runs.csv), [camera and deletion checks](checks) | Native pixels, with panel-specific interpolation, plus source Dice cutoffs. The one-view models evaluated later on these images have their [own tables](earlier). |
| How stable are the first two contrasts? | [Resampling groups](groups), [single-image deletions](checks/leave_one_photo.csv) | The source/schedule analysis varies what is resampled. A filename or visual grouping need not coincide with a structure. |
| Which scores were used on Concrete400 and pavement distress? | [Follow-up](follow), [two resolutions](resolution), [label omissions](omissions) | The pavement reference includes other distress. Only Concrete400 determines the registered one-view performance decision. |
| Does controlling false alarms on the source carry over? | [Bridge and masonry](area_early/policies.csv), [concrete](area_late/policies.csv) | The source policy here calibrates to a 1% **source FPR**. The area policy uses at most 1% of all target area. These differ from both matched target FPR and the primary source Dice cutoff. |
| How much labeling error survives screening? | [Carrier audit](details/carrier.json), [teacher totals](details/teacher.csv), [image-level intervals](details/teacher_uncertainty.json) | Existing annotations, no new human ratings. The same image can enter multiple teacher counts. |
| What changes with the review unit, ordering or compute budget? | [Earlier window checks](details/earlier_windows.csv), [ordering costs](details/cost.json), [measured resources](details/resources.json) | The window check is descriptive on earlier panels. Resource ratios use the same source and repetition for numerator and denominator. |

The earlier [release summary](../primary) reports 721 bridge images without individual crack annotations. One image has **zero evaluable pixels** under the ignored-area rule. The [count check](ignored/mean.csv) shows 720 evaluable negatives and the same mean of 719 flagged by Paired. Removing the wholly ignored image from the inspection queue and refilling it does not change mean hits. The image is retained in the original panel. The [script](audit_void.py) checking whether a selected location intersects ignored area requires the original bridge annotations. It is the one table above that cannot be regenerated in full from nonspatial observations alone.

## Model and file names

In the historical tables, the two digits of a direction index the source and then the destination in the order CrackTree260, CRACK500, CrackLS315, CFD and S2DS. Direction 01 starts at CrackTree260. Three schedules are indexed 0, 1 and 2. The raw folder contains **5,520 evaluation records in ten families**. The 92 method-by-family entries include controls, earlier implementations and repeated uses of fitted states. They are dependent.

* `past_common` uses the same 64 TUT carrier images, which are disjoint from the destination collections. `source` is the starting model, `replay` a source update, `H` Hard, `st` self-training, `direct` Direct, `direct_screened` Screened Direct, `union` Paired, `union_shuffle` Shuffled, `v6` Prior and `v6_unlinked` Prior with the two links removed. The separate [older screened-bank reconstruction](../records/analysis/exact) isolates the original procedure. It has different inputs and must not be averaged with this family.
* `past_mechanism` includes independent Confidence (`union_self`), Local shuffle (`union_local`), the clean-image controls and the symmetric divergence term. `past_mixcommon` starts with the source and CSF mixture, and `past_strong` uses U-MiT. `past_single` includes Single (`one_conf`), Direct-1 (`one_direct`) and ablations. `past_labels` uses training-carrier labels and equal-count controls.
* `history`, `history_b`, `history_c` and `history_mix` are destination-specific diagnostic experiments. They include exploratory variants. Each design.json fixes the arm order and records the digests of the per-fit table and the bootstrap array. A score from these observed targets cannot establish independent generalization.
* The review window is a fixed cell block. A region is a connected predicted component. These objects and their empty counts are different.

## Numerical replay without a GPU

Use a clean checkout at [transfer-evidence-v2.0.6](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/transfer-evidence-v2.0.6) or a later release. Run from the repository root with CPython 3.12 and assertions enabled. The first command needs only the standard library.

```text
python -B study/evidence/replay_evidence.py
python -B study/evidence/replay_evidence.py --assets DIRECTORY
```

For the second command put all six files in [SCORE_ASSETS.sha256](SCORE_ASSETS.sha256) in DIRECTORY. Retrieve them from [the numerical release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/transfer-evidence-v2.0.6). Install NumPy, SciPy and Pillow. The reader verifies hashes before extraction, creates a fresh temporary directory and replays the recorded scores, count curves, matched regions, model comparisons and resamples. Use `--stage transfers` or `--stage surveys` to run one part after verifying the downloads. Floating-point entries are compared numerically. The historical run identities and resampling arrays are checked against SHA-256.

* transfer_scores.zip wraps the ten original [family archives](TRANSFERS.sha256). queues15.zip supplies the complete region paths. The response of each method is matched to the score and prediction hashes of the corresponding historical run.
* survey_scores.zip holds the original field records, paired summaries, group and deletion arrays, LSU camera results, ordering checks, teacher counts and input manifests. For the masonry teacher audit it uses the repeat with the same code as the bridge calculation.
* later_scores.zip holds the subsequent numerical records for Single, controls, resolution, label experiments, two area rules and earlier windows. occupancy_set.zip supplies carrier counts. reptiming16.zip contains the isolated warm-up and measurement metadata, 15 measured groups of four fits, and summary.
* No photographs, provider spatial annotations or unrestricted copies of third-party pretrained weights are distributed in these archives. The data providers and their licenses are identified in the applicable protocols.

## Recomputing predictions

The numerical replay starts with measured observations. To generate predictions, follow [the original data and model guide](../records/RESTORE.md), then the [registration](../registration), [evaluation](../evaluation), [single-view](../one_view), [label control](../follow_checks) and [input](../follow_inputs) records. Use a separate directory and retain the code versions in each protocol. Raw inputs require their original permissions.

The destination-specific loop is [retrospective.py](../registration/retrospective.py). Pass the ordered arms from the corresponding design.json with `--arms`, and `--base mix` for history_mix. [frozen_history.py](frozen_history.py) scores previously fitted common, mechanism or strong states on the exposed historical targets. [further_history.py](further_history.py) extends the loop to single, labels and mixcommon. The [common-queue check](common_queue.py) recomputes the common states, verifies their logits and records complete region paths. [summary_checks.py](summary_checks.py), [group_extra.py](group_extra.py), [teacher_field.py](teacher_field.py), [retro_one.py](retro_one.py) and [latent_summary.py](latent_summary.py) cover the descriptive follow-up analyses. All conclusions are conditional on the files and rules for their own stage.
