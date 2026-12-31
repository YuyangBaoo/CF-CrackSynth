# Reproducing paired insertion and partial-label verification

The original [paired-insertion-v2.1.1 release](https://github.com/YuyangBaoo/CF-CrackSynth/tree/paired-insertion-v2.1.1) preserves the fitted states, protocols and primary numerical record. This checkout adds [matched control checks](control_checks/) and [updated figure sources](plates/README.md). The [earlier study](README.md) and the [original code](../LEGACY.md) use different methods and samples.

## A first check without any downloads

From the repository root, with standard Python 3.11 or later and assertions enabled, run

```sh
python -B study/check_current.py
```

For the numerical checks we used CPython 3.12 with NumPy, SciPy, Pillow and DuckDB. In a separate environment run

```sh
python -m pip install numpy scipy pillow duckdb
python -B study/check_current.py --numerical
python -B study/control_checks/verify_controls.py
```

The [driver](check_current.py) lists each check. It invokes each script in a separate process and stops at the first failure. The numerical checks also reconstruct the registered field contrasts and run simulated examples with tied scores and partial observations. They read the included records, without provider photographs, network access or a GPU. Files with trained states are needed only for prediction or parameter checks. The [control checks](control_checks/) read the frozen records in this checkout and test the scan over the false-positive rate interval. The separate two-archive option in that guide also regenerates the survey draws and continuous comparisons.

## Find a number

| Article | Records | What to reproduce |
| --- | --- | --- |
| Earlier CF-CrackGuard | [Split map](records/catalog/CPENG9187-INDEX.csv), [reconstruction](records/PAIR_REPLAY.md), [first CiF decision](records/analysis/C/decision.csv), [spatial controls](diagnostics/) | The original target-informed coefficients were retired. The controlled global rerun retains the first failed comparison. |
| Table 1 and Figs. 1–3 | [Transfer results](evidence/transfers/), [common false regions](evidence/regions/), [screening](evidence/details/), [rendering](registration/) | Choose `past_common` for the ordinary two-edit rows and `past_single` for the one-edit rows. Each of the 20 directions is retrospective, with three matched starts. Do not pool different model families. |
| Table 2 and Figs. 4–5 | [First decisions](primary/), [estimates and contrasts](evidence/field/), [influence of grouping](evidence/groups/), [later one-edit rows](evidence/earlier/) | At equal pixel false-positive rate, use the two registered contrasts. For the last column of each panel use the cutoff chosen on the source. The [ignored-area check](evidence/ignored/) distinguishes 720 evaluable negative bridge photographs from 721 without individual crack annotations. |
| Restoring real cracks | [Design and contrasts](carrier_tests/), [per-model results](carrier_tests/results/models.csv), [omission controls](evidence/omissions/) | The diagnosis reuses examined collections. It tests whether existing positives account for some of the training difference. |
| One edit and resolution | [Registered outcome](follow_result/), [individual fits](evidence/follow/), [alternative grid](evidence/resolution/) | Preserve the 97.5% lower limit for Single minus Paired before rounding. Both performance tests failed. |
| Table 3 and Fig. 6 | [Decisions](audit_decisions/), [complete-mask verification](audit_results/), [window comparison](audit_windows/) | Restrict to Paired minus Direct for the 30 primary comparisons. An area charge is per comparison. The combined area of many comparisons is larger. Keep the image-block and whole-level tests separate. |
| All six figures | [Drawing sources, numerical inputs and provider instructions](plates/) | Figures 3 and 4 use the numerical records in this checkout. Figures 1, 2, 5 and 6 also use the listed provider files. Use `--score-diagnostic` for the earlier score-only Fig. 2. |

In the transfer files, the first digit of a direction denotes the source and the second the destination. Codes 0–4 mean CrackTree260, CRACK500, CrackLS315, CFD and S2DS. Training schedule indices are 0–2. Common names include `H` for Hard, `direct` for Direct, `union` for Paired, `union_shuffle` for Shuffled, `union_self` for Confidence and `one_conf` for Single. Some archived files use Reassigned for Shuffled. The [field definitions](evidence/) give the exact units by file. In particular, a fraction of 0.01 is 1%, and a difference of 0.01 is one percentage point.

## Recompute the tables from measured scores

Keep archives compressed and place the named files together in a separate directory. Use the original filenames. Only download the group needed for the calculation. The two largest replay programs use temporary storage and may take several minutes.

| Numerical group | Release | ZIPs | Names and digests |
| --- | --- | ---: | --- |
| Transfer and field results | [transfer-evidence-v2.0.6](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/transfer-evidence-v2.0.6) | 6 | [Transfer score files](evidence/SCORE_ASSETS.sha256) |
| Restricted decisions, full scoring and window comparison | [survey-verification-v2.0.5](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/survey-verification-v2.0.5) | 6 | [Survey score files](audit_results/SCORE_ASSETS.sha256) |
| Matched training disclosures | [label-restoration-v2.0.4](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/label-restoration-v2.0.4) | 2 | [Disclosure score files](carrier_tests/SCORE_ASSETS.sha256) |

```sh
python -B study/evidence/replay_evidence.py --assets DIRECTORY
python -B study/audit_results/verify_results.py --assets DIRECTORY
python -B study/carrier_tests/carrier_check.py --scores DIRECTORY
```

These calculations check stored observations and resampling results. They do not generate independent predictions from images. The detailed records describe any checks that additionally require provider labels.

## Trained states and generating predictions

The [archive index](archives.csv) lists the tag, filename and SHA-256 of every downloadable study ZIP. Form the URL by replacing TAG and FILE in `https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/TAG/FILE`. GitHub's automatic source-code ZIP and tarball are separate. For each tag use the file list in the release or the index.

| Stage | Source and weights | How to use them |
| --- | --- | --- |
| Earlier sources and pairing controls | [study-v1.0.0](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/study-v1.0.0) | [Older numbered archives](DOWNLOADS.md), [data reconstruction](records/RESTORE.md) and [case checks](diagnostics/) |
| Primary fits | [registered-pairs-v2.0.0](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/registered-pairs-v2.0.0) | Five common archives. [Rendering and training](registration/README.md) |
| Other starts and mechanisms | [registered-evaluation-v2.0.1](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/registered-evaluation-v2.0.1) | Five control and five mechanism archives. [Field scoring](evaluation/) |
| One-edit methods | [single-view-v2.0.2](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/single-view-v2.0.2) | Five archives per family for main runs, ablations and other controls. [Protocol and implementation](one_view/) |
| Training label tests | [label-diagnostics-v2.0.3](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/label-diagnostics-v2.0.3) | Five supervised control archives. [Diagnostics](follow_checks/) and [later inputs](follow_inputs/) |
| Matched restoration | [label-restoration-v2.0.4](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/label-restoration-v2.0.4) | Fifteen optional weight archives indexed by source and seed, each with 25 states. [Inventory](carrier_tests/inventory.csv) |
| Partial verification | [paired-audit-v2.0.4](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/paired-audit-v2.0.4) | Reuses fitted models. See the [verification rule](audit_protocol/), [whole thresholds](audit_cutoff/), [eligible cases](audit_inputs/) and [record before scoring](audit_decisions/). |

Check any listed files present in a directory with the first command, or require the complete set of ZIPs for one tag with the second.

```sh
python -B study/check_current.py --archives DIRECTORY
python -B study/check_current.py --archives DIRECTORY --tag registered-pairs-v2.0.0
```

Read the rights and input instructions first. Use a separate working directory with the required original files. The project provides split identifiers, selection rules, hashes and pair-generation code. Original photographs, dense provider masks, externally trained weights and CSF-50K inputs remain with their providers. The file digest for a ZIP, the serialized state digest and the prediction digest serve different checks. Compare like with like.

### Try a model with a single archive

For a CPU prediction, obtain only [common_0.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/registered-pairs-v2.0.0/common_0.zip) and an image you can use. Run the commands from a complete checkout in an isolated environment. The author check used Python 3.12, CPU PyTorch 2.8.0, torchvision 0.23.0, segmentation-models-pytorch 0.5.0, NumPy 2.5.1, SciPy 1.18.1, Pillow 12.3.0 and scikit-image 0.26.0. No pretrained encoder or downloads at inference are required.

```sh
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install segmentation-models-pytorch==0.5.0 numpy scipy Pillow scikit-image
python -B study/check_fits.py common_0.zip
python -B study/predict.py common_0.zip
python -B study/predict.py common_0.zip --key 0_0_union --image example.jpg --out prediction.npz
```

The [model checker](check_fits.py) verifies the archive digest before opening the ZIP. It checks the fit record, source calibration where registered, model identity, finite tensors and the tensor digest. Use `python -B study/check_fits.py --all DIRECTORY` only to check all 885 model entries across 50 ZIPs. These counts include source models. They are entries rather than a count of independent replications. More than one archive folder is allowed. For the older numbered archives see [check_weights.py](check_weights.py).

The [prediction example](predict.py) lists the available keys if no image is specified. For one image it invokes the recorded network and transformation on a 256 by 256 grid. The output contains the logits, probability scores, mask at the source probability cutoff, original height and width, cutoff, model identity and input-grid digest. Use `numpy.load("prediction.npz", allow_pickle=False)`. The source mask is a different quantity from recall at 1% target FPR. A single unannotated image cannot establish that operating point.

### Recompute the examples in Figure 5

For an end-to-end comparison obtain the [original masonry files](plates/README.md) and place both unmodified provider archives in MASONRY. Keep the names `masonry_crack_images.zip` and `masonry_crack_masks.zip`.

```sh
python -B study/check_examples.py common_0.zip MASONRY
```

The [comparison](check_examples.py) reads photographs 041 and 019, verifies the RGB and annotation digests, and evaluates both Direct and Paired. At the stored whole-level survey thresholds the author CPU check found no changed cells in any of the four maps. The change in native true-positive pixels was +707 on image 041 and −79 on image 019. The displays use the crops specified in [plate5.py](plates/plate5.py). Full-frame and crop counts differ.

On the same four predictions the mean absolute probability differences from the archived grids ranged from 0.00000386 to 0.00000658. At the separate source thresholds, one of 262,144 decisions changed (Direct on 019). Exact tensor matches need not imply bitwise prediction agreement across builds. Full numerical replay and the figure renderer use the archived observations.

## Sensitivity to the random sample

The [repeated-sampling check](REDRAWS.md) calculates how often new random addresses on the same surveys would lead to correct, incorrect or deferred decisions. It includes a comparison at the same number of answers. This check uses complete counts after scoring and is separate from the original decisions.

## Order of access

The public history is maintained by the authors. It documents the recorded rules and outputs. It cannot demonstrate independent custody of annotations. For example, the [two survey inventories](https://github.com/YuyangBaoo/CF-CrackSynth/commit/8e514a37535b9907812093319967f7ac1266f76d) preceded the [partial decisions](https://github.com/YuyangBaoo/CF-CrackSynth/commit/c463c31f13a8c5d696fe729eafea989c9b0b1196), followed by [scoring with all masks](https://github.com/YuyangBaoo/CF-CrackSynth/commit/08c24ed65f382c010a77d9999ded0ad0c4bfa829). A nominal coverage statement concerns the design for fixed surveys under correct labels. It cannot guarantee performance on another structure or the time an inspector will spend.
