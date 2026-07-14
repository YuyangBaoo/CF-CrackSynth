# Dataset and evaluation protocol

The 0714 evidence snapshot uses project-relative, pixel-free manifests as the
public interface to external datasets. Raw images and annotations remain with
their original providers and are never committed to this repository.

## Frozen benchmark splits

| Dataset | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| CrackTree260 | 182 | 26 | 52 |
| CRACK500 | 1,896 | 348 | 1,124 |
| CrackLS315 | 220 | 31 | 64 |
| CFD | 82 | 11 | 25 |
| S2DS-crack | 139 | 22 | 27 |
| CSF-50K | 40,000 | 5,000 | 5,000 |

The exact counts and identifiers are stored under
[experiment_data/0714/protocol](../experiment_data/0714/protocol). The
CrackLS315 training split has 220 images; pair construction used 215 usable
non-empty masks.

## Main estimand

- five source datasets × five target datasets;
- 20 off-diagonal source-to-target cells as the primary cross-domain unit;
- five diagonal cells retained as supplementary evidence;
- seeds 0, 1, and 2;
- eight methods: Real-only, Real + Aug, CrackGen, CopyPaste-R,
  CopyPaste-H, CSF-50K, Self-training, and CF-CrackGuard; and
- three seeds averaged within each cell before the 20-cell macro mean.

The complete main matrix therefore contains 600 run-level rows. Probability
thresholds are selected using source validation data only; target-test labels
are reserved for final reporting.

## Metrics and stress tests

The protocol reports Dice, clDice, Boundary-F1, pixel AP, overall pixel FP
rate, and diagnostic hard-background FP rate. Independent target-test FROC
evaluation reports FP regions per image and component recall. RDD2022 is used
as a field stress test with frozen source-validation thresholds, FP regions
per image, and public-box recall.

Definitions and aggregation rules are frozen in
[metric_definitions.md](../experiment_data/0714/protocol/metric_definitions.md)
and [experiment_protocol.md](../experiment_data/0714/protocol/experiment_protocol.md).

## Local canonical layout

Converters in the historical cf_cracksynth package can build a local canonical
tree after users obtain datasets from their official sources:

    database/
      raw/                         # local only, never committed
      canonical/
        images/<dataset>/<split>/
        labels/<dataset>/<split>/
        controls/<dataset>/<split>/
        manifests/<dataset>.jsonl
      splits/

The sanitized public manifests contain identifiers, roles, dimensions, and
split information but no paths to private infrastructure and no third-party
pixels.
