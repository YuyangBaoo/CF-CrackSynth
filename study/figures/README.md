# Eight figures for the controlled evaluation of pixel pairing

Use the drawing code at tag **figures-v1.1.1** with the unchanged [study-v1.0.0 data and checkpoints](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/study-v1.0.0). The six-figure scripts in the data archive document the earlier layout. The eight-figure code runs independently of those earlier plotting scripts.

| No. | Question | Data and program |
|---|---|---|
| 1 | Which model screens pixels, and which one learns? | Pair 50, CiF 2928. [Selection and training](workflow_plot.py) |
| 2 | What is lost by changing partners while holding scores fixed? | [Two measured scores per view](readouts.json) and [all model groups](correspondence_plot.py) |
| 3 | How does each transfer behave at the same pixel false-positive rate? | [Twenty directions, three methods and paired intervals](transfer_plot.py) |
| 4 | What changes when the edit, starting weights or partner assignment change? | [Repeated-view control, crossed banks and refits](effects_plot.py) |
| 5 | Can a crack land entirely outside the original photograph? | Pair 15, CiF 5986. [Pixel replication and masking](padding_plot.py) |
| 6 | Which predictions changed, including on a negative photograph? | [Reference overlays and exact changes](cases_plot.py), [counts on all 480 photographs](photo_counts.csv) |
| 7 | What do the screening and operating thresholds do? | [CiF 330, pooled teacher overlap and cutoff crossover](screen_plot.py) |
| 8 | Which photographs receive checks at equal workload? | [CiF 1323 and 28, then the later 1,324 photographs](review_plot.py) |

The first CiF test did not meet either planned superiority criterion. The extra checks and the case selections here are descriptive and post hoc. The later inspection sample and DeepCrack replication answer different questions. These programs read fitted results only.

## Smallest redraw

From the repository root in a Python 3.12 environment, install NumPy, Pillow, ReportLab and PyMuPDF. Keep assertions enabled. The following three figures require only the Git checkout. Outputs are one vector PDF per figure plus a JSON log of label positions and image sizes.

~~~sh
python -B study/figures/build.py 2 3 4
~~~

The default output is `figures-out` under the current directory. Set `CP_OUT` to use a different directory. The reference fonts are Times New Roman and Arial. The Windows default folder is `C:/Windows/Fonts`. Use `CP_FONTS` for an authorized local copy of the eight files `times.ttf`, `timesbd.ttf`, `timesi.ttf`, `timesbi.ttf`, `arial.ttf`, `arialbd.ttf`, `ariali.ttf` and `arialbi.ttf`. On Linux, set `CP_LIBERATION` to the folder with Liberation Serif and Liberation Sans in Regular, Bold, Italic and BoldItalic, such as `/usr/share/fonts/truetype/liberation2`. Set these variables before running the command. Font substitution changes the appearance of type.

## Check the four photographs against the full sample

Follow the [download and extraction guide](../DOWNLOADS.md) for archives 16, 25 and 27 in a new directory outside the checkout. For the shell examples below use absolute paths for `ROOT` (a checkout at the figure tag) and `WORK` (the extraction directory). Archive 16 supplies `records/`. Archives 25 and 27 contribute different files to `diagnostics/`. From the checkout, run the following check with NumPy. It requires no photographs, trained weights or GPU.

~~~sh
export CP_RECORDS="$WORK/records"
export CP_DIAGNOSTICS="$WORK/diagnostics"
export CP_OUT="$WORK/eight-figures"
python -B "$ROOT/study/figures/photo_counts.py" "$CP_RECORDS" "$CP_DIAGNOSTICS"
~~~

[The six rows](photo_counts.csv) compare Paired with Insert, Paired with Hard, and Insert with Hard at source-selected cutoffs and a common 0.50 cutoff. For each photograph and method we compute the mean true-positive count, false-positive count and Dice over the same 15 fits. The script checks the model and input identifiers and compares each of 45 source-threshold arrays with the original operating counts. Each photograph counts once in a contrast. The first five outcome counts partition 374 positives by the signs of the two count changes. Higher true-positive and false-positive counts on the same photograph indicate a tradeoff. Dice is calculated separately for each fit before averaging. The median difference covers all 374 positives in percentage points. False-positive comparisons on 106 negatives appear separately.

## Redraw all eight figures

Prepare the [CiF photographs](https://huggingface.co/datasets/ibm-research/cif-dataset/tree/758cdc9295456971027ee44553c2db013a60993b/data) under the [CDLA-Permissive-2.0 terms](../licenses/CDLA-Permissive-2.0.txt). Follow [Replaying real cases](../diagnostics/#replaying-real-cases) for packages, shard numbers and input format. With the environment above, set `TRAIN` and `TEST` to the directories containing the provider training and test shards, respectively. Set `CP_LIBERATION` if using Liberation fonts.

~~~sh
cd "$CP_DIAGNOSTICS"
mkdir -p cases
python -B rep/view_profiles.py backgrounds "$CP_RECORDS" "$TRAIN" cases
python -B rep/case_checks.py "$CP_RECORDS" "$TEST" rep/tiles cases/checked
python -B rep/case_crops.py cases/checked
python -B rep/teacher_case.py "$CP_RECORDS" "$TEST" cases
python -B rep/workload_cases.py "$CP_RECORDS" "$TEST" cases/workload
python -B "$ROOT/study/figures/build.py"
~~~

The renderer checks that the native photograph in Fig. 5 has 653 columns and 490 rows. The lower right area is the replicated last pixel of the photograph. Visible stripes in the other two padded areas follow the last column and row. A separate grid gives the 292 core pixels by block. The display pairs the archived insertion measurements with the photograph before insertion.

For the print version, leaders in Fig. 6 mark example pixels. Each leader is checked against the reference and prediction. Text boxes are placed only on true negatives. In Fig. 6, the first two details come from the lower median change in each direction relative to Hard for class-2-only positives at the first CrackTree260 fit. The mixed-label and negative examples use the lower median reference area and Paired false count, respectively. Within each of the first two 608-pixel details, the marked 64-pixel square maximizes the number of predictions that differ between Insert and Paired. Ties use row and then column order. The square uses no reference information once the detail is fixed. Counts beside the photographs use the whole image. Counts beside the magnifications use only the marked squares. In Fig. 8, each example has the lower median label area in its group. There were 114 photographs gaining a hit and 19 losing one under the fixed allocation. Cells follow the native aspect ratio and each hit is checked against the original label grid.

## Recalculate the numerical examples

This optional step requires archive 26, authorized CrackTree260 masks, and a compatible CPU model environment. Follow [the pair replay steps](../diagnostics/#replaying-real-cases) to create `pairs/50` and `pairs/15` in the extracted diagnostics directory, including `pairs/15/original.npy`. The three example weights belong under `$WORK/example_models`. With all paths set as above, run

~~~sh
python -B "$ROOT/study/figures/measure.py" "$CP_DIAGNOSTICS" "$WORK/example_models" "$CP_RECORDS" --pairs "$CP_DIAGNOSTICS/pairs"
~~~

[The verification program](measure.py) checks both training fingerprints, evaluates the Insert model on the native and edited views, and compares the values with [the small measurement record](readouts.json). The two extrema in Fig. 2 are selected by the native score only. The two-pixel example reuses the fitted model and the training pair, so it is an illustration of the arithmetic. The calculation over all 59,720 eligible exterior pixels uses the exact expectation over permutations. The block sums in Fig. 5 are generated from the actual core. Coordinates in the JSON start at zero. Labels in Fig. 1 start at one. Hardware and library versions can affect floating-point predictions, so the numerical check allows small differences. The original figures use the reference values.

All source images and original annotations stay with their providers. The [software license](../../LICENSE) and the [CiF terms](../licenses/CDLA-Permissive-2.0.txt) apply to their respective materials.
