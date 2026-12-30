# Does the halo label obscure the effect of extending the margin?

The core is the transformed trace. The halo is the part of the blur support outside it. A darkened neighbor may still be background. In the original training objective, the inserted-view segmentation target is positive on the core and zero on eligible pixels elsewhere. Extending the margin into the halo can therefore impose conflicting gradients there.

This is a post hoc sensitivity analysis for the **20 historical real-only transfers only**. The five collections were already used in earlier work. It does not change the first CiF test or the later DeepCrack replication and it does not set a new rule for choosing models. Use tag **figures-v1.2.0** with the unchanged [study-v1.0.0 records and weights](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/study-v1.0.0).

## Verify the results

From the repository root, run the following with the standard Python library and assertions enabled. A GPU and provider images are unnecessary.

~~~sh
python -B study/halo/report.py study/records
~~~

[The report program](report.py) checks the study code identity, pilot, run manifest, recorded controls, model and bank identifiers, source threshold selection, three false-positive budgets and the four tables. There are 240 new training outcomes, each paired with an existing control. The controls for the technical pilot were also refitted. The pilot is counted once. For a stronger numerical check use [archive 16](../DOWNLOADS.md) extracted outside Git. In the examples, `ROOT` is the absolute checkout path and `REC` is the full extracted records directory.

~~~sh
python -B "$ROOT/study/halo/report.py" "$REC"
python -B "$ROOT/study/halo/costs.py" "$REC"
~~~

The second check uses the [original training and timing logs](costs.py). It verifies model identities and the 100-update schedule for each original run before reporting training-loop times. Those timers exclude data preparation and scoring. The separate frozen-network timing used generated, device-resident inputs. It estimates forward-pass cost on the study device. It does not measure end-to-end inspection time.

## What changes

All methods use the same 64 accepted pairs per transfer, the same real-only starting states for each of three seeds, the same replay and input order, optimizer, 100 updates, weights, threshold selection and scoring. In the new fits the halo is excluded only from the two terms of inserted-view segmentation, including both their reductions. Source replay, the native zero-label term and the linked score domains are unchanged. The edited image is identical in both conditions. Predictions can still depend on neighboring pixels through the network.

| Method | Additional penalty relative to Insert |
|---|---|
| Insert | None |
| Paired | Match eligible exterior scores and request a 0.20 lift on the core. |
| Within | Average the two Paired penalties over all within-image permutations, separately in each domain. |
| Support | Extend the Paired margin to the full support. |

## Reading the tables

- [Fits](by_run.csv) gives both conditions, all methods and all run identifiers. [Group means](means.csv) gives the four means in each condition by target and overall. R1 and P1 are recall and precision at 1% pixel FPR. R05 and R2 use 0.5% and 2%. AP is average precision. Dice, centerline Dice, boundary F1 and the operating FPR use source-selected cutoffs. Rates are percentages. Cutoffs are probabilities.
- [Differences](contrasts.csv) are first minus second in percentage points. The `ignored_minus_negative` rows report the change in that contrast after omission. Runs are averaged within each direction, then directions get equal weight. The sign counts are over 20 direction means. The omission limits are the smallest and largest R1 contrasts after excluding each target in turn. They are sensitivity summaries, with no new superiority test.
- [Geometry](coverage.csv) counts halo locations, those with at least one channel byte altered, and pairs with any such change. Each bank contributes once irrespective of reuse across conditions and seeds.
- [Numerical records](fits.zip) contain design, pilot and execution receipts and 60 JSON files. Each file has four new results, the four control identifiers and the accepted-bank digest. No photographs, donor masks, executable objects or model weights are packaged in this archive.

Across the 1,280 accepted pairs, at least one input channel changed at 1,590,617 of 1,627,178 halo locations (97.75%). Dropping the halo from inserted segmentation reduced absolute R1 for all four methods. The full margin reduced mean R1 relative to the core margin by 0.0742 percentage points with zero labels and 0.1317 points with the halo omitted. In the latter setting 16 of 20 directions and all five target means favored the core. The full-minus-core estimates remained between −0.1596 and −0.0873 points when dropping any one target.

Without a segmentation label on the halo, Paired exceeded Insert by 0.0929 points, while Paired minus Within was −0.0017 points. The latter difference ranged from −0.0097 to +0.0116 across the five target omissions. A larger contrast with Insert can coexist with lower absolute recall and little advantage over the permutation mean. The analyses are conditional on these models and training data.

## Optional GPU refit

The [reconstruction guide](../records/RESTORE.md) describes provider inputs, the CUDA environment and the commands to create `PROJECT/data` and restore the real-only source models in `PROJECT/A` from archive 17. Use the full records directory from archive 16. Choose a new output directory outside the reference tree. The commands below assume `PROJECT`, `REC` and `ROOT` are absolute paths.

~~~sh
export PYTHONPATH="$REC/core:$REC"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
export OUT="$PROJECT/halo-replay"
python -B "$ROOT/study/halo/halo_fit.py" pilot "$PROJECT/data" "$PROJECT/A" "$REC" "$REC/core" "$REC/dev" "$OUT"
python -B "$ROOT/study/halo/report.py" "$REC" --fits "$OUT" --pilot-only
python -B "$ROOT/study/halo/halo_fit.py" run "$PROJECT/data" "$PROJECT/A" "$REC" "$REC/core" "$REC/dev" "$OUT"
python -B "$ROOT/study/halo/report.py" "$REC" --fits "$OUT" --tables "$OUT" --write
~~~

[The training program](halo_fit.py) first checks gradients on a small constructed input. The technical pilot then compares the unmodified optimizer runs for CrackLS315 to CFD, seed 0, against the archived state digests, losses and evaluation records. The full pass requires that pilot. Identical tensor hashes require a compatible numerical environment. Keep new calculations in a separate directory. The last command creates tables there and leaves the reference tables unchanged. The [checksums](SHA256SUMS) cover the numerical archive, tables, documentation and scripts.
