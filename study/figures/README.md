# Nine figures for the controlled evaluation of pixel pairing

The drawing scripts and derived measurements are at **figures-v1.2.0**. The [study-v1.0.0 release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/study-v1.0.0) supplies the unchanged reference data, evaluation records, source states and case models. The plotting code inside archive 27 preserves an earlier layout. Use this directory for the nine figures.

| Figure | Question | Program and observations |
|---|---|---|
| 1 | Which pixels receive supervision? | [Training procedure](workflow_plot.py) on CiF 2928, accepted pair 50. The network shapes are schematic. |
| 2 | What changes if two pixels trade partners? | [Exchange at fixed scores](correspondence_plot.py) on CFD 094 and [measured costs](worked.json). |
| 3 | How much recall does each method achieve at the same false-positive rate? | [Three matrices and two contrasts](transfer_plot.py) for 20 directions. |
| 4 | Do the label, starting state and pixel assignments matter? | [Image and label controls, crossed training histories and penalty refits](effects_plot.py). |
| 5 | Where do decisions change on two earlier examples? | [Paired and Insert predictions](original_plot.py) and [counts for three methods and three runs](fixed_cases.csv). |
| 6 | Where is a trace outside the camera frame? | [CiF 5986](padding_plot.py), replicated edges, count map and two contrasts. |
| 7 | When do more true detections come with false alarms? | [Four additional photographs](cases_plot.py) and [all 480 photographs](photo_counts.csv). |
| 8 | What fraction of labeled pixels does the teacher admit as background? | [CiF 330 and two denominators](screen_plot.py) with uncertainty across input files. |
| 9 | Which positive photographs receive checks at the same budget? | [CiF 1323 and 28](review_plot.py), then 1,324 later photographs. |

Neither planned superiority contrast passed on the first CiF test. The case selections, correspondence controls and subgroup summaries are descriptive. The later allocation sample and DeepCrack replication address separate questions. The [halo sensitivity](../halo/) preserves these distinctions.

## Smallest redraw

From the repository root in a Python 3.12 environment, install NumPy, Pillow, ReportLab and PyMuPDF. Keep assertions enabled. The following three figures require only the Git checkout. Outputs are one vector PDF per figure plus a JSON log of label positions and image sizes.

~~~sh
python -B study/figures/build.py 2 3 4
python -B study/figures/budget_groups.py study/records
python -B study/halo/report.py study/records
~~~

The default output is `figures-out` under the current directory. Set `CP_OUT` to use a different directory. The reference fonts are Times New Roman and Arial. The Windows default folder is `C:/Windows/Fonts`. Use `CP_FONTS` for an authorized local copy of the eight files `times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf`, `arial.ttf`, `arialbd.ttf`, `ariali.ttf` and `arialbi.ttf`. On Linux, set `CP_LIBERATION` to the folder with Liberation Serif and Liberation Sans in Regular, Bold, Italic and BoldItalic, such as `/usr/share/fonts/truetype/liberation2`. Set these variables before running the command. Font substitution changes the appearance of type.

## Check the four photographs against the full sample

Follow the [download and extraction guide](../DOWNLOADS.md) for archives 16, 25 and 27 in a new directory outside the checkout. For the shell examples below use absolute paths for `ROOT` (a checkout at the figure tag) and `WORK` (the extraction directory). Archive 16 supplies `records/`. Archives 25 and 27 contribute different files to `diagnostics/`. From the checkout, run the following check with NumPy. It requires no photographs, trained weights or GPU.

~~~sh
export CP_RECORDS="$WORK/records"
export CP_DIAGNOSTICS="$WORK/diagnostics"
export CP_OUT="$WORK/nine-figures"
python -B "$ROOT/study/figures/budget_groups.py" "$CP_RECORDS"
python -B "$ROOT/study/figures/photo_counts.py" "$CP_RECORDS" "$CP_DIAGNOSTICS"
~~~

[The six rows](photo_counts.csv) compare Paired with Insert, Paired with Hard, and Insert with Hard at source-selected cutoffs and a common 0.50 cutoff. For each photograph and method we compute the mean true-positive count, false-positive count and Dice over the same 15 fits. The script checks the model and input identifiers and compares each of 45 source-threshold arrays with the original operating counts. Each photograph counts once in a contrast. The first five outcome counts partition 374 positives by the signs of the two count changes. Higher true-positive and false-positive counts on the same photograph indicate a tradeoff. Dice is calculated separately for each fit before averaging. The median difference covers all 374 positives in percentage points. False-positive comparisons on 106 negatives appear separately.

## Redraw all nine figures

Prepare the [CiF photographs](https://huggingface.co/datasets/ibm-research/cif-dataset/tree/758cdc9295456971027ee44553c2db013a60993b/data) under the [CDLA-Permissive-2.0 terms](../licenses/CDLA-Permissive-2.0.txt). Follow [Replaying real cases](../diagnostics/#replaying-real-cases) for packages, shard numbers and input format. With the environment above, set `TRAIN` and `TEST` to the directories containing the provider training and test shards, respectively. Set `CP_LIBERATION` if using Liberation fonts. Install the additional packages for [pair reconstruction](../records/PAIR_REPLAY.md). Set `CP_ORIGINALS` to an absolute directory containing these five unmodified files, obtained under the original terms.

| File | Used for |
|---|---|
| `6309.bmp` | CrackTree260 donor for Fig. 1 |
| `094.jpg`, `0071-1.bmp` | CFD background and CrackLS315 mask for the Fig. 2 check |
| `20160329_094452_1_721.png`, `LiuHuan_SXX_3554.bmp` | CRACK500 and CrackTree260 reference labels for Fig. 5 |

Each name is resolved through the [original index](../records/catalog/CPENG9187-INDEX.csv) or the pair record. The software checks input digests. It never downloads provider data.

~~~sh
cd "$CP_DIAGNOSTICS"
mkdir -p cases
python -B rep/view_profiles.py backgrounds "$CP_RECORDS" "$TRAIN" cases
python -B rep/case_checks.py "$CP_RECORDS" "$TEST" rep/tiles cases/checked
python -B rep/case_crops.py cases/checked
python -B rep/teacher_case.py "$CP_RECORDS" "$TEST" cases
python -B rep/workload_cases.py "$CP_RECORDS" "$TEST" cases/workload
python -B "$ROOT/study/figures/measure.py" --cfd-only
python -B "$ROOT/study/figures/build.py"
~~~

## The fixed examples and the denominator

For Fig. 2 the background also appeared in the earlier study. Pair 29 in the real-only CrackLS315 to CFD rerun supplies the donor, position and random draw. No old test-specific settings or old predictions are reused. [The recorded fields](scores_29.npz) are two float32 model score arrays at 256 × 256. A and B are the lowest and highest native scores among 62,225 eligible exterior pixels. The lines connect analytic assignments of these scores. The score scale is logarithmic, with the lowest scores grouped only for display. Costs use unrounded values. At 0.50 the numbers flagged before and after insertion are 0 and 55 on the 146 core pixels, 0 and 13 on the 760 halo pixels, 0 and 0 on the eligible exterior, and 253 and 254 on the excluded 2,405 pixels. This is a training illustration.

For Fig. 5 the scene identities, directions and illustrative seed 1 follow the earlier examples. For **each fit**, keep the last whole score group at or below 1% pixel FPR on the **full target test split**. A photograph can have a different FPR. Each mark in the two difference maps denotes one decision change, enlarged for legibility. Nearby marks may touch. The gray shading records occupancy by at least one reference pixel in a 4 × 4 cell. Counts always use individual pixels. The [packed decisions](decisions.npz) contain model outputs only. All 18 combinations of example, method and seed are retained. [Verification](budget_groups.py) checks model identifiers, denominators, confusion counts, decision hashes and agreement with the reference score tables. Running it against archive 16 additionally checks the 180 original scoring records.

[The 48,888 rows](at_budget.csv) cover 1,358 target files, four other sources, three training runs and three methods. [Positive denominators](test_totals.csv) identify files with no annotated crack. We sum across files, sources and runs within each filename parent, then count the 370 parents once. In the [summary](budget_groups.csv), 174 of 304 positive parents gain true positives under Paired relative to Insert. On 84 of these, false positives rise too. Of the remaining positives, 15 tie and 115 lose hits. False alarms increase on 33 of the 66 negative parents. Parent medians, pooled pixel counts and equal-transfer means have different weights. These summaries were computed after the evaluation and do not change its decisions.

The renderer checks that the native photograph in Fig. 6 has 653 columns and 490 rows. The lower right area is the replicated last pixel of the photograph. Visible stripes in the other two padded areas follow the last column and row. A separate grid gives the 292 core pixels by block. The display pairs the archived insertion measurements with the photograph before insertion.

For the print version, leaders in Fig. 7 mark example pixels. Each leader is checked against the reference and prediction. Text boxes are placed only on true negatives. In Fig. 7, the first two details come from the lower median change in each direction relative to Hard for class-2-only positives at the first CrackTree260 fit. The mixed-label and negative examples use the lower median reference area and Paired false count, respectively. Within each of the first two 608-pixel details, the marked 64-pixel square maximizes the number of predictions that differ between Insert and Paired. Ties use row and then column order. The square uses no reference information once the detail is fixed. Counts beside the photographs use the whole image. Counts beside the magnifications use only the marked squares. In Fig. 9, each example has the lower median label area in its group. There were 114 photographs gaining a hit and 19 losing one under the fixed allocation. Cells follow the native aspect ratio and each hit is checked against the original label grid.

## Recalculate the numerical examples

This optional step requires archive 26, authorized CrackTree260 masks, and a compatible CPU model environment. Follow [the pair replay steps](../diagnostics/#replaying-real-cases) to create `pairs/50` and `pairs/15` in the extracted diagnostics directory, including `pairs/15/original.npy`. The three example weights belong under `$WORK/example_models`. With all paths set as above, run

~~~sh
python -B "$ROOT/study/figures/measure.py" "$CP_DIAGNOSTICS" "$WORK/example_models" "$CP_RECORDS" --pairs "$CP_DIAGNOSTICS/pairs"
~~~

The [case check](measure.py) verifies the two training fingerprints, evaluates the CiF Insert model, and compares against [the archived CiF measurements](readouts.json). The latter preserve the earlier numerical example and the corner-pixel values in Fig. 6. The current Fig. 2 uses **CFD**, checked separately by `--cfd-only`. Coordinates in the measurement files start at zero. Row and column labels in Fig. 1 start at one.

## Optional inference replay

Obtain the authorized data, restore the A states and rerun the historical A fits according to [the reconstruction guide](../records/RESTORE.md). The commands below assume that `PROJECT` points to that new project with its original data and generated model states. `WORK` must hold the reference records from archive 16. Use the original CUDA stack and fresh output names. Run the pair command in the full records directory.

~~~sh
cd "$CP_RECORDS"
export PYTHONPATH="$CP_RECORDS/core:$CP_RECORDS"
python -B replay_pairs.py one --image "$CP_ORIGINALS/094.jpg" --mask "$CP_ORIGINALS/0071-1.bmp" --bank A/rank/crackls315_to_cfd --number 29 --out "$WORK/cfd-29"
python -B "$ROOT/study/figures/measure_route.py" "$CP_RECORDS/core" "$PROJECT/models" "$WORK/cfd-29" "$WORK/worked.json" --maps "$WORK/scores_29.npz"
python -B "$ROOT/study/figures/replay_budget.py" "$CP_RECORDS/core" "$PROJECT/data" "$PROJECT/models" "$CP_RECORDS/retrospective_scores" "$WORK/new-budgets"
~~~

[The replay](replay_budget.py) checks each model, scoring budgets and the original operating counts before writing a new set of predictions. Re-encoded ZIP containers may have different byte digests. Compare the arrays and individual entries. Floating-point differences or different library builds can change exact predictions. The reference figures use the measured study results. The links to the [software license](../../LICENSE) and [CiF terms](../licenses/CDLA-Permissive-2.0.txt) apply to their respective materials.
