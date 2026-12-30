# A one-view reduction of paired crack insertion

This is a follow-up after the [paired experiment](../registration) and its [primary result](../primary). It has its own question, outcomes, transfer panels and decision rule. Read [the design](ONE_PROTOCOL.md), [acquisition list](one_sources.json), [frozen plan](one_lock.json) and [model identities](one_states.json) together. The release tag `single-view-v2.0.2` is the dated snapshot before the two later archives were acquired. It is version history maintained by the study authors, not an independent trial registry.

## Verification

From a clean checkout run the following commands with Python 3.11 or later. The first command needs only the standard library. It verifies all listed files, both earlier public records, all eleven arms and the source calibration identifiers. It does not require a GPU, images, local training archives or any authentication.

```sh
python -B study/one_view/check_single.py
python -B study/one_view/exact_cost.py
```

The second command requires NumPy and checks 24,576 identities for the two ratios. Its two explicit two-site examples show that an ordering of the collision cost and the sum of contradiction masses does not in general extend to a sum of ratios with separate denominators. The checks in `validate_one.py` also compare the gradient of the one-image loss with the gradient obtained when the identical trace and predictions are copied into both views.

## Models and screening

The [initial rule](one_plan.json) and [single-image decision](single_decision.json) refer to the five historical validation collections. They contain no later evaluation estimates. The earlier [profile plan](later_profile_plan.json) and [validation output](pilot_exact.json) retain negative development results. The additional matched controls in `one_checks.py` were defined after that decision.

To repeat the training, create a fresh working copy separate from all public files, using the [earlier instructions](../registration/README.md) and the same local inputs. Add the Python files from registration, evaluation and this directory to the working copy. Use the earlier lock, scoring, common fit records, input bank and model directory. Keep local inputs and provider files outside version control. The 7-arm command includes the two pilot arms. The second command also checks that the actual first views agree with the pre-existing paired inputs.

```sh
python -Bu one_view.py --verify-first --sources 10234 --seeds 120 --arms one_conf,one_direct,one_pos,one_entropy,one_noratio,one_nolog,one_positive_ratio
python -Bu one_checks.py --seeds 012 --sources 01234
python -Bu one_identity.py states rebuilt.json
```

The decision concerns three arms. The other nine one-image variants cannot be substituted for them. Only the paired arm is drawn from the earlier table. To compare a reconstructed training run, compare the actual tensors, source calibration inputs, arm names and thresholds. Training records also contain timing measurements so byte equality of a newly timed record with an archived record is not expected.

## Scoring

The file `one_reader.py` constructs each new evaluation roster before inference. It uses image identities, thumbnails and provider member names. The raw archives, deduplication vectors and model inputs are not distributed here. A second record of the exact filenames, exclusions and panel digests is required before scoring. Use `one_score.py` with those digests, then `one_result.py` for the paired decision. The numerical comparison uses no photographs once the score vectors have been produced. The 512-square check in `one_native.py` is a sensitivity analysis. The isolated time and memory measurements in `one_speed.py` have separate criteria. Fit records, hardware, versions and replay instructions are needed to audit timings.

The results at earlier transfers, including those produced using TUT labels in a separate diagnostic, are retrospective. The [paired decision](../primary/primary.json) is not recalculated, relabeled or replaced by any analysis here.
