# Point checks for cross-domain crack maps

Given a photograph and a fixed detector, the objective is to correct a crack map with spot checks and to estimate how much crack area the corrected map still misses. A single learned comparison assigns six weights to each query–check pair. Each reply contributes to a positive or a negative sum. Withdrawing that contribution lets the same model evaluate a checked location without using its own reply. A second withdrawal measures dependence between two checks.

[External evaluation protocol](PROTOCOL.md) · [Provider files](inputs.csv) · [Training images](sources.csv) · [Weight hashes](weights.sha256) · [Earlier automatic study](../study/CURRENT.md)

[Study release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.0.0) · [Single-photo workflow](FIELD.md) · [Full reconstruction](REBUILD.md) · [Observation condition](THEORY.md)

## Replay the numbers

Download **NumericalEvidence.zip** from the release. Put it in the repository root. Python 3.10 or newer with NumPy is enough to recompute the two main contrasts and the subsequent test of shared masks. No extraction, images or GPU are needed. The external SHA-256 values are in [artifacts.sha256](artifacts.sha256). The command verifies the internal digest for each member.

```bash
python -B -m point_checks.replay NumericalEvidence.zip --verify-all
```

Each row below is a gain on the same inspection draws. The intervals use 5,000 resamples of complete lots, retaining all training runs and draws. All point readings come from existing reference masks.

| Question | Comparison | Change | Interval |
|---|---|---:|---:|
| Recall at 1% background false-positive rate | Point network vs Guided U-Net, 128 expected checks | +2.432 points | 97.5% [1.952, 2.929] |
| Absolute error in missed area | Shared checks vs equal split, misses per 10,000 pixels | 6.030 fewer | 97.5% [4.685, 7.414] |
| Recall on three new collections | Shared masks and point update vs refit excluding 15 replies, exactly 128 checks | +1.707 points | 95% [1.261, 2.120] |
| Recall on those same three collections | Shared masks and point update vs 128 separate decodes | +1.948 points | 95% [1.341, 2.493] |

The first two rows average three fits and five common draws on 3,165 photographs in four collections. A tuned SAM 2 led the separate first-draw comparison at 77.67% versus 75.54% for the point network. On the next 2,667 photographs we ran three fits and one common exact-count draw. The eight-mask update reached 77.69%. Its mean absolute error was 6.86 per 10,000 unchecked pixels versus 6.75 for separate decoding. The three-collection average includes an advantage over the point-only model on dams and a small deficit on the other two collections.

For the complete analysis use [the report commands](REBUILD.md#replay-the-full-tables). The sign conventions and contents of the numerical archive are in [the results index](RESULTS.md). The earliest design and each extension remain available under their original commits.

## Version 1 protocol and fitted states

The [lock release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-lock-v1.0.0) contains FittedPointModels.zip. It has 36 fitted states and their training losses. Verify it against [archive.sha256](archive.sha256) and the individual entries against [weights.sha256](weights.sha256) from your working directory. No provider images, masks or third-party weights are redistributed.

Run Python commands from the repository root. The examples assume a private working directory designated by WORK. Use Python 3.12 and [the listed dependencies](requirements.txt) in a clean environment. Use the matching PyTorch distribution for your platform. Exact arithmetic checks require only the standard library. The numerical tests require NumPy, SciPy and scikit-image. The model tests require PyTorch. No test needs field images.

```bash
python -B -m point_checks.exact
python -B -m point_checks.test_audit
python -B -m point_checks.test_scores
python -B -m point_checks.test_model
python -B -m point_checks.test_model --device cuda --model "$WORK/fitted"
```

The standard library test enumerates possible Bernoulli samples using fractions. The numerical audit checks both residual and direct totals with and without splitting. The model test compares algebraic withdrawals with explicitly masked predictions for empty lists, padding, a single check and repeated cell indices. The spatial tests exercise tied scores, native counts and lot assignment.

## Rebuilding from source photographs

Use the [canonical training index](../study/records/catalog/CPENG9187-INDEX.csv) and the earlier study's [acquisition instructions](../study/README.md). Obtain the released U-MiT checkpoint from [CrackSegFlow](https://github.com/BabakAsadi94/CrackSegFlow). Save it as U-MiT_best_val.pth. See [detectors.py](detectors.py) for the expected SHA-256. The optional SAM comparison uses [SAM 2](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) and the official SAM 2.1 Hiera Small checkpoint with postprocessing disabled. Use the upstream licenses and obtain the data from their providers.

```bash
python -B -m point_checks.source "$CANONICAL_PARENT" "$WORK/U-MiT_best_val.pth" "$WORK/bank"
for s in 0 1 2
do
  python -B -m point_checks.fit "$WORK/bank/points" "$WORK/refit" --seed "$s" --arms learned image global radial bilateral distance appearance original disjoint copy
done
python -B -m point_checks.convolution "$WORK/bank" "$WORK/refit" --prepare --seed 0
for s in 1 2
do
  python -B -m point_checks.convolution "$WORK/bank" "$WORK/refit" --seed "$s"
done
for s in 0 1 2
do
  python -B -m point_checks.convolution "$WORK/bank" "$WORK/refit" --profile --seed "$s"
done
```

[view_order.csv](view_order.csv) gives all 1,460 RGB batch slots. Only rows with selected equal to 1 are retained. [bank.sha256](bank.sha256) records the 54 point files used for fitting. Checkpoint replay is the basis for evaluation. Training from scratch can vary with floating-point libraries. The inference boundary in [prediction.py](prediction.py) accepts features and sparse replies. Dense count aggregation belongs to [scores.py](scores.py).

## Reading the experiment

The external protocol uses new collections, independent Bernoulli observations and common point lists across competing algorithms. Fixed-rate recall is an offline comparison of rankings. The missed-area estimate refers to a separate map at the specified zero cut. The source study and its matched automatic baselines remain available in [study](../study/). All point-assisted comparisons require additional observations.
