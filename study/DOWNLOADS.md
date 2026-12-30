[Open the study-v1.0.0 release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/study-v1.0.0)

# Controlled evaluation of pixel pairing in cross-domain crack segmentation

This version separates labeled insertion from the extra loss on corresponding pixels. Across 20 historical transfers from real-only starts, pairing added 0.070 percentage points of recall at a 1% pixel false-positive rate over insertion alone. The two planned pairing contrasts did not meet the superiority rule on the first CiF panel. The later DeepCrack replication and exploratory diagnostics have distinct roles.

The [nine-figure guide](figures/) at tag figures-v1.2.0 uses the same archives. The tag also includes [counts under the 1% budget](figures/budget_groups.csv) and [240 additional fits for the halo sensitivity](halo/). The new records are in Git. The archives have not changed. The original plotting programs in archive 27 retain the earlier six-figure layout.

## Start with the smallest check

A checkout at this version is sufficient to verify the reported contrasts in standard Python 3.11 or later.

~~~sh
python -B study/check.py
python -B study/diagnostics/check_tables.py
~~~

See [the study guide](https://github.com/YuyangBaoo/CF-CrackSynth/tree/study-v1.0.0/study) for the split records and method labels. The [diagnostics guide](https://github.com/YuyangBaoo/CF-CrackSynth/tree/study-v1.0.0/study/diagnostics) covers the loss identity, case selection, padding and threshold controls, and figure reconstruction.

## Choose the files you need

| Download | What it contains |
|---|---|
| 16 Study Records | Experiment code, fixed plans, split and exclusion records, main results and the material for CPU recalculation |
| 25 Case Records | External pair and eligibility records, case score tiles, review grids and intensity counts |
| 27 Controls | Earlier selection and test-use records, diagnostic scripts, figure code, loss and refit records, paired resampling vectors, device checks and an internal checksum list for 25 and 27 together |
| 26 CiF Example Models | Three fitted networks for the four illustrated test photographs, as numerical arrays |
| 24 Pair Replay | A small standalone route to reconstruct any of 6,400 historical training pairs, also in 16 |
| 09 TUT Development Weights | Three starting states used for separate validation |
| 17 Real Source Weights | Fifteen real-only starting states, group A |
| 18 Historical Source Weights | Fifteen archived mixed starting states, group B |
| 21 Matched Source Weights | Fifteen starting states from matched substitution, group M |
| SHA256SUMS | Digests of the nine numbered archives |

### Recompute the numerical results

Save 16, 25 and 27 into a local directory named `downloads`. Run the commands below from the root of this version, substituting your download path as needed. Use a short new path for `recheck`, especially on Windows. For the additional fitted examples, download 26 too and add `--models` to the extraction command. The extractor checks the ZIP files against the digests in the checkout and never downloads data.

~~~sh
python -B study/extract_release.py downloads --out recheck
cd recheck
python -m pip install -r diagnostics/requirements-cpu.txt Pillow scipy
python -B diagnostics/verify_results.py records
cd records
python -B reproduce.py check
python -B rebuild_tables.py --only integrity
python -B rebuild_tables.py ../rebuilt
~~~

Use Python 3.12 for these checks. The [full reconstruction guide](https://github.com/YuyangBaoo/CF-CrackSynth/blob/study-v1.0.0/study/records/RESTORE.md) lists separate steps and dependencies for fitting and scoring models. To check individual ZIP files without extraction, use `python -B study/extract_release.py downloads --verify` from the project root. Use `--all` to require all nine. With PyTorch and NumPy installed, `python -B study/check_weights.py downloads` checks all 48 development and source states on CPU against their recorded tensor digests.

Original images, annotations, CSF synthetic pairs and third-party starting weights must be obtained from their providers. CiF records include the provider license. The records document measured research results and their limitations. They do not establish safety for field deployment.
