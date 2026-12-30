# Restricted verification of a model update

This is the protocol deposit for a later experiment. It contains no results on the two named collections, images or image masks. Read [the decision and reporting rules](VERIFY_PROTOCOL.md) first. The learning comparisons already reported in [primary](../primary) and [follow_result](../follow_result) remain in force.

## What is frozen

The code, provider filenames and revisions, object hashes, image-group roles, 105 primary and secondary model identities and earlier upstream dependencies are fixed by survey_lock.json. The earlier public checkpoint and 150 additional trained states per collection remain descriptive. Run `python verify_audit.py` in this folder. The proof tests run without any provider files or GPU. Use Python 3.12 with NumPy, SciPy and Pillow. Use a working directory populated with the exact upstream files named in the lock, or put their folders on PYTHONPATH with registration first. Do not mix identically named older scripts in study/records into this run.

```text
python test_envelope.py
python test_survey.py
```

The first test enumerates tied rankings and reference completions. The second runs the complete release and later-block logic on artificial arrays, with large tie groups. For real inference, use the frozen experiment layout and environment from [registration](../registration), [evaluation](../evaluation), and [one_view](../one_view). The additional historical enrollment files are in [follow_inputs](../follow_inputs). Use exactly the file roles and paths recorded there.

## Order of execution

From a populated working directory, carry out the following steps. The two provider downloads are separate from any inference.

```text
python survey_inputs.py prior inputs decoded new_panels
python survey_inputs.py fetch tunnel inputs
python survey_inputs.py fetch sz inputs
python survey_inputs.py build audit_inputs
```

Check the enrollment receipt locally, archive it and record the SHA-256 of audit_inputs/record.json as R. After enrollment the model runner receives the immutable files. Each label requested by the ranking algorithm is charged at the full area of its score cell. The transfer check has a separate reader. Run both collections before releasing any full-reference metric.

```text
python survey_blind.py sealed tunnel R
python survey_blind.py sealed sz R
python survey_report.py seal sealed decisions
```

Publish the sealed commitments before proceeding. H below is the SHA-256 of the published decisions/receipts.json. Run the following program for each collection D (tunnel and sz) and each ROLE (all, additional and strong).

```text
python survey_truth.py D ROLE R decisions/receipts.json H sealed unmasked
python survey_report.py audit sealed checked unmasked
```

For a CPU-only replay use the published compressed count curves and the compact checked/reference.json in place of the unmasked directory. Compressed gaps represent runs with no positive increment. No positions, images, raw scores or mask arrays are required to replay the bounds. The random whole-image controls and block resamples require their own recorded arrays or regeneration. Independent hardware can perturb floating-point rankings slightly. Both stages of a new comparison must use the same hardware and reproduce hash-identical score maps or be flagged.

The sources retain their own terms. The provider archives and restricted pretrained weights are not redistributed.
