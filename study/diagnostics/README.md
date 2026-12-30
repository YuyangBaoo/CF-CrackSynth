# What changes when pixel partners change?

The controlled experiment holds the images, labels, starting model, minibatch order and updates fixed. The extra loss can help even when pixel identities convey no information. Two refits measure that possibility at the scale of a photograph and at the scale of a small block.

The first CiF test did **not** meet either planned superiority criterion for paired training. All the diagnostics here were specified after inspecting outcomes. They explain the measurements and cannot change the original decisions. The fixed plans are internal records of the calculations.

## Choose a check

| Goal | Location | Inputs |
|---|---|---|
| Check aggregates and paired contrasts | Git checkout, `study/diagnostics/` | Python 3.11 or later |
| Recompute the diagnostic CSVs, including the intervals | The [versioned release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/study-v1.0.0) | Archives 16, 25 and 27, Python 3.12 and NumPy |
| Verify the three sets of example weights | Same directory after unpacking 26 | The files above plus archive 26 |
| Run the example networks | See the example below | Provider photographs, PyTorch and matching model dependencies |
| Reconstruct a training pair | See the pair instructions below | One provider mask and one unaltered CiF training shard |
| Fit the models again | See the last section | Separate working project, provider data, starting models and GPU |

### Compact check

Run from a clean checkout at the project root. Keep assertions enabled throughout.

~~~sh
python -B study/check.py
python -B study/diagnostics/check_tables.py
~~~

The second command checks the diagnostic manifest, matches 640 additional pair recipes to their recorded digests and reconstructs 150 matched sets of six models. It checks the identity between the three mean contrasts, relates them to the original reports, verifies threshold components, loss bounds and the two padding controls. It uses the adjacent compact study files. Individual images, dense scores, resampling arrays and all model weights are excluded from Git.

### Full numerical check

Use an empty directory **outside** the checkout. Put the files of archive 16 directly in `records/`. Extract 25 and 27 at the same parent level. Each supplies different files in `diagnostics/`. Keep the two archives together and separate from the compact checkout, which has a different manifest. The following paths must exist.

~~~text
records/panelcache/ready.json
records/analysis/C/decision.csv
diagnostics/rep/tiles/
diagnostics/rep/report/
diagnostics/SHA256SUMS
~~~

From this parent directory run the following in a fresh Python environment.

~~~sh
python -m pip install -r diagnostics/requirements-cpu.txt
python -B diagnostics/verify_results.py records
~~~

Optionally pass a new directory after `records` to retain the reconstructed CSVs. The check reads local files only. It verifies the manifest first, then checks recipe identities and case choices, aggregates saved counts, loss terms and scores, and recomputes intervals from matched resampling vectors. It compares every field to `rep/report/` with relative tolerance 1e-9 or absolute tolerance 1e-10 for numeric values. These tests cover arithmetic and provenance. To check the actual predictions, run the networks separately.

## Which data informed the earlier choices?

We treat the five historical test collections as exposed during development. The [earlier search code excerpts](rep/history/selection.json) show why. The search fit the alarm threshold on source validation. A separate step passed the target test split to the evaluator and used the resulting overlap and false-positive measures to rank candidate weights. The record identifies the selection risk. It does not connect every candidate to each subsequent setting.

The [60 earlier results](rep/history/historical_fits.csv) link 55 formal and five pilot runs to their fitted configurations and score file digests. They recover the historical Dice of 0.4297425. This number is excluded from the estimates of transfer performance. Pair limits, synthetic replay counts and weights varied by target. Archive 16 allows a second join to the 60 matching configuration digests among the 90 training records in `original_v6_ledger.csv`.

The [TUT test records](rep/history/tut_prior.csv) describe 60 earlier baseline predictions on 282 test images apiece. The new choice of one cap and one weight used just the 139 validation images for scoring. The 979 retained training files, 139 validation files and 282 test files have disjoint image and mask digests. The same checks found no exact match between TUT development files and the five historical collections. This cannot rule out related photographs or common sites. The compact and full checks repeat these comparisons and the validation calculation.

## What was fixed and what did the splits separate?

[Event times](rep/report/test_order.csv) identify the files, fields and digests for each step. The first CiF record fixes 195 model–method–run combinations. Its timestamp precedes the image identity check, the mask cache and the scoring logs. There is no independent log of the first CiF download in this archive. The DeepCrack follow-up records the training data and filenames before the model lock and the test request afterwards. The later review plan and request use the remaining 56 CiF test files. The machine timestamps provide an internal chronology. They do not certify prior human access or constitute a public registration.

[Identity counts](rep/report/cif_identity.csv) separate file, identifier and pixel matches. All 168 photographs with a known site in the first sample share a site key with training. In the later sample, 48 identifiers repeated training identifiers with different pixels. Six different records repeated image pixels, five from training and one within the new set. They were excluded. Among the 1,324 retained photographs, 581 shared a known site key with training, 45 had other known site keys and 698 lacked one. Site and structure keys are hashes of provider fields. They cannot establish geographic independence. Files serve as batches for the review comparison.

The [seed means](rep/report/by_seed.csv) hold out each source in turn as well as giving each seed separately. Columns store differences in recall as fractions. Multiply by 100 to express differences in percentage points. The seed standard deviation describes three averages and the omitted-source estimates reuse the original fits. These checks do not estimate site-level sampling uncertainty.

The small check also reproduces the direct Hard versus Paired regional contrasts at identical integer false counts and the comparison after insertion in the four-method analysis. It reports the sensitivity to omitting CFD targets. The full check rebuilds the event and identity reports from the released records and verifies all 195 first-sample result digests.

## Reading the records

A is the historical real-only start. B is the archived mixed start. C is the first CiF panel. D is the later DeepCrack replication. E is the remaining CiF sample with a separate workload outcome. The samples, resolutions and labels differ. No result here estimates independence between photographs taken at the same site.

R1 is recall at 1% pixel false-positive rate. P1 is precision at that point. AP is noninterpolated average precision over groups of tied scores. Rates and differences are fractions in the CSVs. Multiply a difference by 100 for percentage points. R1 and P1 require target labels and are unsuitable for setting a deployment threshold.

| Files within `rep/report/` | What to read |
|---|---|
| `spatial_values.csv`, `spatial_fits.csv` | One row per arm or one row per matched set of arms |
| `spatial_means.csv`, `spatial_contrasts.csv` | Equal-weight means within each series |
| `correspondence*.csv` | Paired difference between aligned and randomized partners. The two arms reuse the same original parent resamples |
| `bounds*.csv` | Mean observed cost, exact random mean and sorted extrema at fixed scores. A fraction near one means little room for a lower cost with other assignments |
| `grid*.csv`, `threshold*.csv` | Separate score and cutoff changes on the historical and DeepCrack grids and on the first CiF sample |
| `padded*.csv` | Training records intersecting replicated edges and sensitivity to excluding their parent photographs |
| `masked*.csv` | Same inputs, target loss restricted to positions with centers inside the photograph |
| `dark*.csv` | Fixed darkness ranking without learning and a within-photograph random allocation at the same flagged count |
| `operating*.csv`, `transitions*.csv`, `workload*.csv`, `allocation.csv` | Predictions at source cutoffs and changes in review allocation. A photograph with one selected labeled pixel counts as reached. Capture measures the fraction of all labeled pixels selected |

The padding check repeats the same pairwise comparison in three ways. The original fit uses the full resized window. The restricted fit removes short images and rebuilds the banks. The masked fit preserves the RGB tensors, image order and placements and drops the losses at grid centers outside the original photograph. The [within-bank changes](rep/report/masked_by_source.csv) use matched draws of the same test photographs. Positive values favor Paired when it appears first. The [omission check](rep/report/masked_omissions.csv) excludes each source in turn from the means without retraining. Its 95% intervals and the 95% intervals for the other padding checks are descriptive. The five first-sample decisions retain their original 99% intervals.

The code calls Hard `H`, Insert `v6_unlinked` and Paired `v6`. Within replaces the extra paired penalty by its exact average over permutations within each photograph, separately for core and exterior pixels. Local also restricts each permutation to a 16 by 16 block. Centered uses the observed penalty minus the Within penalty. At fixed scores each partner has probability 1 divided by its group size. Sorting with prefix sums evaluates the exact expectation. Training is nonlinear, so adding the two effects of the refits need not give the effect of the original penalty.

The earlier `interaction` arm in archive 16 subtracts the random mean with an entire batch as the pool. Here `centered` subtracts the random mean separately within each image. The controls have different reference populations.

Paired minus Insert measures the total change from adding both loss terms. Paired minus Within asks what the correct positions contribute beyond the random assignment penalty. Neither contrast establishes that unmarked regions are safe.

To see the role of position, count the fraction of pixels for which both scores exceed the same level. Random matching replaces it by the product of the marginal fractions. Integrate the excess over levels from 0 to 1. This gives the reduction from random to observed hinge cost per core pixel after adding 0.20 to the native score. Twice the integral gives the reduction in absolute error per exterior pixel without the shift. `rep/identity_check.py` checks 1,746 assignments by exact enumeration, including ties and scores above 1 after the shift. Its optional empirical check uses both reconstructed training pairs.

See [case and score records](CASE_RECORDS.md) for the archive layout, provenance and license.


## Replaying real cases

Use a local working copy of the extracted archives. The examples below are POSIX shell commands, run inside `diagnostics/`. Set `TRAIN`, `TEST` and `MASKS` to absolute paths. Use the original, unaltered [CiF shards](https://huggingface.co/datasets/ibm-research/cif-dataset/tree/758cdc9295456971027ee44553c2db013a60993b/data). Replotting all six figures takes eight CiF shards, two for training and six for evaluation. Only the extra check of full synthetic pairs needs authorized CrackTree260 annotations via `MASKS`. The examples keep provider images on your own disk.

For the image and figure programs install Pillow, SciPy, scikit-image, DuckDB, pycocotools, ReportLab and PyMuPDF. The desktop check used Python 3.12.10, NumPy 2.5.1, Pillow 12.3.0, SciPy 1.18.1, scikit-image 0.26.0, DuckDB 2.0.1, pycocotools 2.0.11, ReportLab 5.0.0 and PyMuPDF 2.2. Use compatible project dependencies for network inference, as described in `records/requirements.txt`.

~~~sh
export CP_RECORDS="$(cd ../records && pwd)"
mkdir -p cases
python -B rep/view_profiles.py backgrounds "$CP_RECORDS" "$TRAIN" cases
~~~

This reads `train_full-00061-of-00188.parquet` and `train_full-00126-of-00188.parquet` and checks the backgrounds against their training fingerprints. The [measurement record](rep/profiles/measurements.json) holds per-window counts, sums across channels and loss assignments for a single 49-pixel transect, plus a bounding box and off-image counts in the padding example. Coordinates in the record begin at zero. Figure 1 uses one-based row and column numbers. The row and center column are median core positions, first across the image and then within that row. The box in Fig. 5 is the smallest axis-aligned rectangle containing the core.

For the optional reconstruction of both complete training pairs, use a new directory `pairs` so the two paths can be compared.

~~~sh
mkdir -p pairs
python -B rep/replay_external.py inspect --number 50
python -B rep/replay_external.py replay --number 50 --records "$CP_RECORDS" \
  --image "$TRAIN/train_full-00061-of-00188.parquet" --mask "$MASKS/6309.bmp" --out pairs/50
python -B rep/replay_external.py replay --number 15 --records "$CP_RECORDS" \
  --image "$TRAIN/train_full-00126-of-00188.parquet" --mask "$MASKS/6202.bmp" --out pairs/15
python -B rep/padding_photo.py "$TRAIN" pairs/15
python -B rep/view_profiles.py check pairs
~~~

The scenes are CiF 2928 and 5986. The first pair illustrates the training recipe. The second was selected to show a failure of replicated-edge padding. For another example supply `--bank` from `rep/data/external_pairs.csv` and the one-based number in that bank. The recipe check tests the complete fingerprint of the arrays consumed by training.

For the four full-image cases, the teacher audit and the two workload examples, use test shards with the names `test_full-NNNNN-of-00076.parquet`. The six values of NNNNN are 00001, 00002, 00014, 00016, 00055 and 00061. The audit uses photograph 330. The workload examples are 1323 and 28. The illustration choices are retrospective and the quantitative results use the complete panels.

~~~sh
python -B rep/case_checks.py "$CP_RECORDS" "$TEST" rep/tiles cases/checked
python -B rep/case_crops.py cases/checked
python -B rep/teacher_case.py "$CP_RECORDS" "$TEST" cases
python -B rep/workload_cases.py "$CP_RECORDS" "$TEST" cases/workload
~~~

To rerun the four illustrated examples, unpack archive 26 beside `diagnostics/` and `records/`. The check command verifies the 546 tensors without PyTorch. The predict command requires the PyTorch and model libraries and uses the four test shards numbered 00001, 00002, 00014 and 00061. Start with photograph 26. Select 0 for all four photographs.

~~~sh
python -B rep/example_models.py check ../example_models --records "$CP_RECORDS"
python -B rep/example_models.py predict ../example_models --records "$CP_RECORDS" \
  --images "$TEST" --image-id 26 --device cpu
python -B rep/example_models.py predict ../example_models --records "$CP_RECORDS" \
  --images "$TEST" --image-id 0 --device cuda --strict
~~~

With both complete training pairs in `pairs` and the example weights, the optional command `python -B rep/identity_check.py "$CP_RECORDS" ../example_models pairs` verifies the cost identity on 12 real score groups.

On the study GPU (GeForce RTX 3090) all 12 arrays of tile scores were reproduced byte for byte. Relative to that run, 530 of 194,088,960 binary decisions differed on the server CPU (AMD EPYC 7642) and 531 differed on the desktop CPU (Intel Core i7-9750H). Each count applies to all positions in four photographs and three methods at threshold 0.10. The two counts are separate comparisons to the GPU. Other processors can give different results. The strict option requires byte identity.

The desktop run used Python 3.12.10, PyTorch 2.8.0+cpu, torchvision 0.23.0+cpu, timm 1.0.22 and segmentation-models-pytorch 0.5.0 on Windows. The maximum absolute change in image Dice was 0.0000376 and all displayed Dice values agreed to four decimal places. On negative image 1474, false counts changed by +20, +8 and −3 for Hard, Insert and Paired. The plots use the original scores. See `rep/data/portability.json` and `rep/devices/desktop.csv` for hashes and differences. To produce a new CPU comparison after reconstructing the cases, use the following command with a new output file.

~~~sh
python -B rep/device_check.py "$CP_RECORDS" ../example_models "$TEST" cases/checked my_device.csv
~~~

In the last column of the four-photograph plot, the highlighted inset is the 64 by 64 region with the most switched binary pixels within the displayed 608 by 608 detail. Ties follow row and column order. The switch map uses no reference labels, dilation or interpolation. Added and removed counts below the inset refer to this region. The whole-photograph counts use the full original resolution.

The original figures use Arial. Set `CP_ARIAL` to a locally authorized folder with `arial.ttf`, `arialbd.ttf`, `ariali.ttf` and `arialbi.ttf`. The default is the Windows fonts directory. For a redraw with Liberation Sans, set `CP_LIBERATION_SANS` to the directory with the four files `LiberationSans-Regular.ttf`, `LiberationSans-Bold.ttf`, `LiberationSans-Italic.ttf` and `LiberationSans-BoldItalic.ttf`. For example, with [Debian fonts-liberation2 2.1.5](https://deb.debian.org/debian/pool/main/f/fonts-liberation2/) the command is `export CP_LIBERATION_SANS=/usr/share/fonts/truetype/liberation2`. This variable takes precedence. Glyph appearance may differ. No typeface is bundled.

With the cases built above, run the following to create the six figures in `art/`. The transfer and attribution plots can also be run alone without photographs.

~~~sh
for plate in method transfer attribution case sensitivity workload
do
  python -B "${plate}_plate.py" || exit 1
done
~~~

## Refitting and scoring the diagnostic controls

Read `records/RESTORE.md` for exact provider versions, environment, portable input assembly, split construction, starting checkpoints and study stages. Preserve the reference archives. Prepare a new working project containing the historical A and B runs including the link controls, the first CiF panel and the DeepCrack replication. Retain the corresponding fitted states, caches, scores, original resampling data and locks. Pass the directory containing `CPENG9187.portable.json` as `INPUT`. The scripts compare against those original records. Successful checks depend on the same data, ordering, software and numeric behavior.

To prevent reuse of reference outputs, copy only the Python modules of `rep/` into an empty working directory. Set `PROJECT` to the rebuilt project directory and `CP_RECORDS` as above. Use absolute paths and one task at a time. These jobs require substantial disk space, host memory and a CUDA device. The two stages first check a small case and then run the full comparison.

~~~sh
set -eu
export PYTHONPATH="$CP_RECORDS/core:$CP_RECORDS"
mkdir -p refit/data
cp rep/*.py refit/
cd refit
run_pair() {
  script="$1"
  shift
  python -B "$script.py" "$PROJECT" pilot "$INPUT" "$@"
  python -B "$script.py" "$PROJECT" run "$INPUT" "$@"
}
run_pair spatial_control
run_pair spatial_external deepcrack
run_pair spatial_external cif
run_pair correspondence_intervals historical
run_pair correspondence_intervals deepcrack
run_pair correspondence_intervals cif
run_pair attainable
run_pair grid_thresholds
run_pair padding
run_pair mask_padding
run_pair dark_control
python -B action_stream.py "$PROJECT" pilot
python -B action_stream.py "$PROJECT" run
python -B screen_check.py "$PROJECT"
~~~

Individual plans include hashes of the code that defined the control. The SHA-256 manifests cover delivered bytes. A fresh calculation can change archive timestamps and floating-point values, so compare the estimates and diagnoses as well as any strict hashes. The code is provided under the [MIT license](LICENSE). See [the CiF terms](LICENSE-CDLA-2.0.txt) and the original providers for rights to other inputs.
