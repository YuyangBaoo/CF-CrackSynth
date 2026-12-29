# Dataset Protocol

> Legacy demonstration. These files document an earlier benchmark-informed procedure. See the [controlled study](../study/) for the fixed protocol and reanalysis.

CF-CrackSynth uses project-relative manifest files as the only training and
evaluation interface.

## Canonical Layout

```text
database/
  raw/                         # user-downloaded original data, never committed
  canonical/
    images/<dataset>/<split>/
    labels/<dataset>/<split>/
    controls/<dataset>/<split>/
    manifests/<dataset>.jsonl
  splits/
```

## Manifest Row

```json
{
  "sample_id": "cfd/train/000001",
  "dataset": "cfd",
  "split": "train",
  "image": "database/canonical/images/cfd/train/000001.png",
  "label": "database/canonical/labels/cfd/train/000001.png",
  "control": "database/canonical/controls/cfd/train/000001.png",
  "caption": "realistic civil infrastructure crack image",
  "width": 512,
  "height": 512
}
```

All paths must be relative to the repository root.

## Label Convention

- `0`: background
- `1`: crack foreground
- Labels are grayscale or indexed PNG files.
- Images are RGB PNG files.

## Benchmarks

The formal protocol uses five crack datasets:

- CFD / CrackForest
- CRACK500
- CrackLS315
- CrackTree260
- S2DS crack subset

Synthetic baselines include CSF-50K, CrackGen-style RRT-ControlNet samples,
copy-paste random backgrounds, and copy-paste hard backgrounds.

Raw datasets are not redistributed by this repository.
