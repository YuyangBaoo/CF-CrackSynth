# Files and fits fixed before evaluating the four new collections

This second record documents retrieval, decoding, eligibility, annotations and the remaining fits. It contains no model predictions or performance on the four collections. The [original protocol](../registration/PROTOCOL.md), primary weights and decision rule are unchanged. The second record is contingent on the study team's access history. The release times and file hashes permit public checks on that chronology. They cannot prove that nobody ever viewed a public dataset.

## Chain of custody

* GitHub published [the design and primary model digests](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/registered-pairs-v2.0.0) at 09:05:19 UTC on 30 December 2026. The first acquisition command for the new photographs and masks began at 09:05:41 UTC. The file records specify times on the acquiring computer. The ground split table, publication records and checksums had already been read, as disclosed in the protocol. Download times do not establish first access to those metadata.
* [Retrieval](retrieval.json) lists all 1,046 files, matching the original file roster. One archive, NCCD-PF, required a second transfer attempt. All checks passed. No replacement or unlisted acquisition entered scoring.
* [Eligibility](eligibility.csv) reports full-raster checksums and correlations. All 6,575 evaluation images and 128 training images passed against the prior index of 8,987 records and earlier accepted images. There were 8,979 distinct historical rasters. The counts are images or tiles. No inference of unique structures or statistically independent sites follows. The first 64 training RGB images by hash in each supplementary training arm passed, so there were no replacements. No new test image or reference entered training.
* [Data](data.json) identifies the ordered, harmonized numerical inputs and references. [Scoring](scoring.json) binds them to the primary models, 75 common-carrier comparator fits and 105 separate training records per destination for bridge and ground cameras. Source networks can recur unchanged. These are counts of fit records, not counts of independent model initializations. All supplementary fits and their validation cutoffs are fixed before any prospective score. The first timestamp already includes the primary and public decoder fits.

## What the references contain

The [decoding log](access.json) gives full counts. Pixel counts refer to stored, native rasters. No image required a display rotation to match the reference. Individual photographs are the resampling units on the two principal panels. Neither roster supplies a cross-photograph structure identifier in the files used here. Site dependence can narrow photograph intervals. No site or parent identifier was inferred from file order.

* dacl10k v2 has 254 nonempty individual-crack masks among 975 public validation photographs. Individually labelled cracks cover 11,358,915 pixels. The main definition ignores the additional 33,105,035 pixels in the alligator-crack class. The alternative includes them. Seven polygon vertices were outside the valid pixel rectangle. The polygon fill clips to the canvas. One orientation tag differed from unity. Stored dimensions agreed with the polygons, and the stored image was used. The roster is separate from the official challenge test. See the [dataset paper](https://doi.org/10.1109/WACV57701.2024.00843) and [toolkit](https://github.com/phiyodr/dacl10k-toolkit).
* All 100 [UK masonry photographs](https://doi.org/10.5281/zenodo.18458458) have some labelled foreground. There are no fully negative photographs with which to estimate the clean-image alarm rate here.
* The [NCCD-PF segmentation partition](https://doi.org/10.5281/zenodo.8215100) has 715 nonempty masks in 5,388 tiles. A preliminary file check had expected the 668 positives reported for classification. That check stopped the first decode. We corrected the check and read the complete segmentation partition as planned. To verify the discrepancy, we matched the separate classification copies by byte digest. All 668 classification positives had a nonempty mask, as did 47 of 4,720 classification negatives. The median positive areas were 662 and 46 pixels respectively. The latter 47 masks contained 3,094 positive pixels in total. See [the provider's technical validation](https://doi.org/10.1038/s41597-023-02839-z). No classification image enters the test a second time. No segmentation label was recoded.
* The [LSU ground-level test](https://doi.org/10.5281/zenodo.22697998) has 112 nonempty masks. The four provider groups contain 22, 40, 30 and 20 photographs in the registered order. Their camera and height labels describe capture conditions. They do not identify independent sites. The secondary fit uses training RGB only. The carrier file is separate from the scoring arrays.

## Reproduce the checks

Use Python 3.12 and the recorded package versions for numerical decoding. With Python 3.11 or later the inventory checks use the standard library alone. In a fresh checkout run these from its root.

```
python -B study/registration/check_protocol.py
python -B study/evaluation/verify_scoring.py
```

For input reconstruction use a private working copy of the contents of study/registration and add the Python files in study/evaluation. Observe the provider licences. With LOCK equal to the SHA-256 of the original lock.json, run both commands once per GROUP, in bridge, uk, nccd, lsu and bridge_support. Decoding lsu produces its training RGB separately. The public protocol and cohort.json identify all source versions.

```
python -B retrieve_cohort.py LOCK GROUP
python -B decode_locked.py GROUP LOCK inputs decoded
python -B narrow_labels.py inputs/nccd/NCCD-PF_Dataset.zip image_class.csv
python -B assemble.py LOCK --audit-only
python -B assemble.py LOCK
```

The last two commands require past.npz, the prior RGB identity index described in the initial lock. Assemble it by running past_support.py with the earlier private data tree and an output filename. The prior identifiers, full-image digests and normalized thumbnails are checked against the initial lock. The eligibility decision and ordered input/reference array hashes are the reproducibility targets. Container timestamps and floating-point correlation values can depend on the machine. For exact reconstruction compare the individual array hashes before comparing archives. Roster-only verification does not require the prior data tree.

The separate bridge and ground fits use generalize.py with the same update, representation and calibration settings, the seven arms in check_secondary.py and the corresponding training file as --set. For the five additional common arms use clean_input.py as the entry point for generalize. Run check_secondary.py with scoring.json, data.json, bridge and lsu as the four arguments on the combined model records. For the actual evaluation pass the recorded digest of scoring.json to field_engine.py. For independent replays, retain the original inventory and record any differences in the local hashes.

This record distributes checksums, provider IDs and derived counts only. It contains no photographs, polygons, masks, private file paths or public-checkpoint weights. Original data owners retain their rights. No result is inferred here.
