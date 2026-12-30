# Registration for a prospective evaluation

Read [the protocol](PROTOCOL.md) and [the lock record](lock.json) together. This snapshot fixes the principal models, file inventory, controls, scoring rule and claims in advance. It contains no new evaluation data or prospective results. Use the annotated tag `registered-pairs-v2.0.0` to recover it. The previous study and all earlier tags remain accessible.

From the root of a clean Git checkout, run `python -B study/registration/check_protocol.py`. This verifies the record and its links to the training and scoring code. Python 3.11 or later is sufficient. The checks in `union_theorem.py` use only the standard library. From a separate copy of this directory with NumPy and SciPy, run `python -B test_area_rank.py`, `python -B test_field.py` and `python -B advance.py union3 valnew recheck.json`. The last command replays the exploratory single-seed gate. The grouped development results are part of the design history. The gate has no standing as independent evidence.

## Model inventory

In models.json, common identifies the real-source fits, strong the updated decoder blocks, and original the unmodified published segmentor. The first two numbers of each model key index the source and training seed, respectively. For example, 0_1_union identifies the registered model with CrackTree260 as source and seed 1. The tensor digest is computed in sorted key order as in [anchors.py](../records/core/anchors.py). It differs from the file digest of a PyTorch archive. A training record contains the rendering digest, calibration curve and checkpoint fingerprint.

For reproduction use a separate working directory based on [the original data guide](../records/RESTORE.md). Keep the registered code together in a subdirectory one level below that workspace. Use the source checkpoints, grouped roles, portable reader and pinned package versions from [the original study](../README.md). Add the original records and records/core directories plus the working subdirectory to PYTHONPATH. Do not train inside the Git snapshot. No previous scores are needed to run the primary method.

```sh
python -B mkdev.py "$PORTABLE" ../A
python -B generalize.py --lock qualify2.json --set tutproxy --out common --weights frozen --arms union,direct,union_shuffle,source,direct_screened,H,v6_unlinked,v6,st,replay --seeds 012 --verify union3
```

Here PORTABLE points to locally reconstructed, licensed inputs. The larger model additionally requires the provider's U-MiT checkpoint, its CSF validation calibration and the decoder pilot records. The original core and its public checkpoint reader are pinned by lock.json. For clarity, the server copy of reference_umit.py used for importing read_model and EXPECTED has SHA-256 2a454a4e1c02f415c67607ae38e5da643e015c7c55b1cd194056152a19247c17. The public copy adds int conversions to three counts in the old volume reporting function. Neither the loader nor the checksum constant differs. That reporting function is unused in these fits. The independent input, calibration and tensor checks in freeze_fits.py run before scoring. A fully reproducible result needs the exact checkpoints and records as well as this design snapshot. Those are separate release assets. The providers retain all rights in their data.

## Interpretation

The main endpoint is recall at a fixed false-positive rate. The analysis conditions on the fitted models and applies area weights to the native reference labels. Whole-tie decisions, source-only cutoffs and a review queue address distinct questions. The primary comparison uses disjoint carrier and evaluation collections. A separately locked adaptation experiment uses the two specified providers' training RGB inputs. Failure of the primary test cannot be offset by a successful secondary analysis.
