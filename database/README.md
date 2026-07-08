# Local Dataset Workspace

Use this folder for local datasets and canonical manifests.

```text
database/
  raw/                         # user-downloaded data, ignored by git
  canonical/
    images/
    labels/
    controls/
    manifests/
  splits/
```

Only lightweight manifest templates or split lists should be committed. Raw
datasets, generated controls, and training caches should remain local.
