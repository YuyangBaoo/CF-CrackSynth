# CF-CrackSynth

**Do two aligned views help a segmenter learn more than the inserted labels alone?** This repository contains the controlled evaluation of that question and the earlier demonstration from which it grew.

[Study and reproduction guide](study/) · [Results by source and target](study/records/analysis/A/direction.csv) · [First CiF decisions](study/records/analysis/C/decision.csv) · [Split map](study/records/catalog/CPENG9187-INDEX.csv) · [Pair replay](study/records/PAIR_REPLAY.md)

[Versioned code, data and weights](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/study-v1.0.0) · [Spatial and operating controls](study/diagnostics/) · [Nine figures and case checks](study/figures/) · [Halo sensitivity](study/halo/) · [Download guide](study/DOWNLOADS.md)

## Recalculate the main comparisons

From a clone of this repository, run the following commands with Python 3.11 or newer. Neither check requires a graphics processor, internet connection, input images or third-party packages.

~~~sh
python -B study/check.py
python -B study/diagnostics/check_tables.py
~~~

The first check verifies the archived inputs, repeats the selection on separate development data, checks the S2DS split, reads 6,400 intervention records and reconstructs the contrasts from individual outcomes. It also checks equal realized false-region counts within matched comparisons. The second checks 640 additional pair recipes, the loss identity, spatial controls, threshold effects and sensitivity to padding. The numerical checks work without refitting the models.

## What changes at equal pixel false-positive rate?

The entries below are pixel recall in percent at a 1% pixel false-positive rate. The final column is the difference in percentage points between the two versions that see identical insertions. Rounding follows aggregation.

| Evaluation | Hard negatives | Labeled insertion | Paired losses | Added by the two losses |
|---|---:|---:|---:|---:|
| Twenty transfers, real-only starts | 27.284 | 32.620 | 32.690 | +0.070 |
| Twenty transfers, archived mixed starts | 64.234 | 63.223 | 63.178 | −0.045 |
| Twenty transfers, matched mixed starts and screens | 54.696 | 51.974 | 51.923 | −0.051 |
| Released U-MiT starting point | 62.744 | 49.551 | 49.293 | −0.258 |
| First CiF evaluation, 480 photographs | 3.017 | 2.905 | 2.906 | +0.001 |
| Later DeepCrack evaluation, 236 images | 34.193 | 43.887 | 43.962 | +0.075 |

The largest real-only change occurs before the pixel comparisons are added. Its sign depends on the initial model and training bank. Neither compound superiority criterion passed on the initial CiF sample. The later study and the diagnostics cannot replace that first result. None of these numbers establishes inspection safety.

### What depends on matching locations?

For real-only starts, the paired loss added 0.070 percentage points over insertion. Replacing each score match with the exact mean over all within-image permutations retained 0.057. The remaining estimate was +0.013 points with a descriptive 95% interval from −0.003 to +0.029. The point estimate alone cannot establish a benefit from spatial correspondence.

An additional check without a trained model ranked pixels by darkness. Recall was 0.31% on the first CiF panel and 65.01% on DeepCrack. The difference limits how far conclusions can travel between these collections. These checks followed the planned experiments. See the [matched estimates](study/diagnostics/rep/report/correspondence.csv) and [untrained reference](study/diagnostics/rep/report/dark_targets.csv).

## Earlier demonstration

The [legacy guide](LEGACY.md) preserves the original tools, images and benchmark summaries. The original target-dependent settings used benchmark feedback. Those results cannot be interpreted as held-out estimates. Use `study/` to reproduce the controlled experiments. Existing paths for the demonstration remain available.

## Data and rights

The repository includes author-written code, research measurements, checksums and reconstruction records. Obtain original photographs, annotations, CSF data and the independent U-MiT weights directly from their providers. See the [data guide](study/records/RESTORE.md) and [third-party notices](docs/THIRD_PARTY_NOTICES.md). The MIT license applies to the project code. Upstream materials retain their own conditions.
