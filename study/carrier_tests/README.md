# Restoring existing cracks on the training photographs

This is a diagnostic experiment developed after the earlier field outcomes. It changes none of the original study decisions. Neither CTCD nor SZCrack enters this experiment. All disclosed labels come from the existing TUT training masks. There were no new readers or field inspections.

## What the experiment tests

What happens to the advantage of a paired loss if both learners receive identical additional trace labels? Across the 20 historical validation transfers, Paired minus Direct at 1% pixel FPR averaged 2.94 percentage points without label restoration. The difference fell to 1.14 when correcting 12 targeted windows per training image, to 2.51 with the same area at random, and to −1.06 with every existing positive restored. Full restoration reduced the gap in 19 of 20 transfers. None of these fits selects a new version of the method.

The [validation summary](results/summary.csv) gives the changes before and after each disclosure. [Field contrasts](results/comparisons.csv) use the same fitted start within each comparison. The interaction is the difference between the two gains, in percentage points. The 2,000 paired resamples condition on the fits. A negative interaction indicates that restoration favored Direct relative to the alternative. It need not mean that either method lost recall. The [unrounded estimates](results/models.csv) and [base fits](results/per_fit.csv) give the separate levels as fractions. For UK masonry the paired advantage before restoration is about 1.45 points in the diagnostic refits. The [original field estimates](../primary/) use the previously frozen models.

The experiment restores *positives*. In a queried area we add existing positives to the synthetic core of each copy. Unedited sites keep their usual treatment under each method. In particular, Direct treats noncore locations as negatives, while Paired and Confidence operate on the common eligible sites. The experiment changes the labels and the eligible sites, so the interaction does not identify a single cause of the training response.

## Reproduction

For a standard-library check with Python 3.11 or later, use the first command from the repository root. The second also checks the individual fits, image counts and resampling distributions. It requires NumPy and the two small numerical archives in [this release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/label-restoration-v2.0.4), placed together in DIRECTORY. Use the third command to verify any one of the optional fitted-model archives without fitting or loading a network.

```sh
python -B study/carrier_tests/carrier_check.py
python -B study/carrier_tests/carrier_check.py --scores DIRECTORY
python -B study/carrier_tests/carrier_check.py --weights DIRECTORY/carrier_0_0.zip
```

- [Checksums for the two numerical archives](SCORE_ASSETS.sha256) cover 375 fit records and 1,500 field scores with per-image arrays and shared draws. They contain no image or mask files.
- [The model inventory](inventory.csv) identifies the start, state, training record and optional archive for every fit. In [the checksum list](MODEL_ASSETS.sha256) the two indices are source and seed. Each of the 15 archives covers one start, 25 PyTorch state dictionaries and 25 corresponding records. The 15 archives total about 20.03 GB. For verification of the reported numerical results only the two score archives are needed. The reader verifies the named file before opening the archive. Use `torch.load(..., weights_only=True, map_location="cpu")` for state dictionaries.
- In the base series, `direct`, `union` and `union_self` denote Direct, Paired and Confidence. In the second series, an assignment such as `edits_union` gives Paired the exact disclosure of `edits` in the base series. All three variants use identical precomputed edits. The base series also tests ignoring existing positives, retaining only confirmed sites, unedited views and pseudo-labels. The [scripts](tile_budget.py) specify all arms.
- Each of 64 carrier photographs has 256 disjoint 16 by 16 windows. Twelve per photograph cost the same grid area as three complete photographs. `edits` ranks by the sum of starting-model probabilities over occurrences outside the cores. `top` and `entropy` use the unedited score or its Bernoulli variance. A simple score rule captured a similar share of native positives. No superiority of the insertion-based query order is assumed.
- For a new fit, reconstruct the licensed inputs in a separate workspace as in [registration](../registration/), including the original common fit records. Copy the scripts from this folder and the [fixed-panel methods](../audit_protocol/) into that working directory. Use the same source paths, packages, original training data, old panel folders and model-state layout. Run `prepare_carriers.py` with the path to the original development archive. This verifies the identities of all 64 photographs. The private mask cache never enters the released archives.

```sh
python -B prepare_carriers.py TUT_ARCHIVE
python -B tile_budget.py trial_tiles 01234 012
python -B matched_truth.py 01234 012 full,edits,random,top,whole,entropy
python -B tile_fields.py uk,distress,concrete,bridge
python -B restored_fields.py uk,distress,concrete,bridge
```

The original expansion was staged. Seed zero was checked before expansion. The base pilot record in the score archive documents the first check. For the paired control, a change of at least half a point at full restoration in either comparison and a majority of transfers in that direction triggered expansion. These are development choices made within the study. Data-provider terms continue to apply.
