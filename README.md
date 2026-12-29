# CF-CrackSynth

**Do two aligned views help a segmenter learn more than the inserted labels alone?** This repository contains the controlled evaluation of that question and the earlier demonstration from which it grew.

[Study and reproduction guide](study/) · [Results by source and target](study/records/analysis/A/direction.csv) · [First CiF decisions](study/records/analysis/C/decision.csv) · [Split map](study/records/catalog/CPENG9187-INDEX.csv) · [Pair replay](study/records/PAIR_REPLAY.md)

## Recalculate the main comparisons

From a clone of this repository, run the following command with Python 3.11 or newer. It needs no graphics processor, network request, image files or third-party packages.

~~~sh
python -B study/check.py
~~~

The check verifies the archived inputs, repeats the selection on separate development data, checks the S2DS split, reads 6,400 intervention records and reconstructs the contrasts from individual outcomes. It also checks equal realized false-region counts within matched comparisons. The experiment archive distinguishes numerical reproduction from fitting the models.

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

## Earlier demonstration

The [legacy guide](LEGACY.md) preserves the original tools, images and benchmark summaries. The original target-dependent settings used benchmark feedback. Those results cannot be interpreted as held-out estimates. Use `study/` to reproduce the controlled experiments. Existing paths for the demonstration remain available.

## Data and rights

The repository includes author-written code, research measurements, checksums and reconstruction records. Obtain original photographs, annotations, CSF data and the independent U-MiT weights directly from their providers. See the [data guide](study/records/RESTORE.md) and [third-party notices](docs/THIRD_PARTY_NOTICES.md). The MIT license applies to the project code. Upstream materials retain their own conditions.
