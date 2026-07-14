# Third-party data and software notices

This repository distributes author-written code, sanitized identifiers,
numeric results, and author-created quantitative graphics. It does not
redistribute benchmark images, annotations, crops, masks, overlays,
qualitative composites, model weights, or third-party baseline repositories.

## Dataset boundaries

| Dataset | Official source | Public-release treatment |
| --- | --- | --- |
| CrackTree260 | [DeepCrack](https://github.com/qinnzou/DeepCrack) | No dataset-specific redistribution grant identified; pixels excluded. |
| CRACK500 | [pavement-crack-detection](https://github.com/fyangneil/pavement-crack-detection) | No dataset-specific redistribution grant identified; pixels excluded. |
| CrackLS315 | [DeepCrack](https://github.com/qinnzou/DeepCrack) | No dataset-specific redistribution grant identified; pixels excluded. |
| CFD | [CrackForest](https://github.com/cuilimeng/CrackForest-dataset) | Non-commercial research terms; redistribution not expressly granted. |
| S2DS | [S2DS](https://github.com/ben-z-original/s2ds) | Academic use only; its terms prohibit sharing/distribution. |
| CSF-50K | [CrackSegFlow](https://github.com/BabakAsadi94/CrackSegFlow) | Academic/non-commercial; official policy prohibits redistribution. |
| RDD2022 | [Figshare v1](https://doi.org/10.6084/m9.figshare.21431547.v1) | Record is CC BY 4.0, but this repository still publishes identifiers and metrics only. |

Public availability is not treated as permission to redistribute a dataset.
Users must obtain each dataset from its official provider and comply with its
current terms. The fuller source and reference audit is available in
[dataset_sources_and_licenses.md](../experiment_data/0714/metadata/dataset_sources_and_licenses.md).

## Software dependencies

The Python environment uses third-party packages including PyTorch,
segmentation-models-pytorch, timm, NumPy, pandas, SciPy, scikit-image, OpenCV,
Matplotlib, Pillow, PyYAML, and tqdm. Those packages retain their own licenses.
An Apache-2.0 license text is retained under docs/licenses for compatibility
with common upstream model-code dependencies; it does not relicense datasets
or this repository's MIT-licensed code.
