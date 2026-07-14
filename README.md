# CF-CrackGuard

[![Python](https://img.shields.io/badge/python-3.9%2B-blue)](pyproject.toml)
[![Code license: MIT](https://img.shields.io/badge/code%20license-MIT-green.svg)](LICENSE)
[![0714 status](https://img.shields.io/badge/0714%20evidence-release%20candidate-orange)](experiment_data/0714/metadata/publication_readiness.json)

> **Repository note.** This repository retains the historical CF-CrackSynth URL
> and Python import namespace. The 0714 manuscript and evidence package use the
> method name **CF-CrackGuard**.

Research code and evidence artifacts for:

**CF-CrackGuard: False-Positive-Aware Adaptation with Unlabeled Target
Backgrounds for Cross-Domain Crack Segmentation**

## 0714 release status

The tracked 0714 quantitative snapshot passes row-count, protocol, and
manuscript-crosswalk checks, but it is a **release candidate rather than the
final dataset release**. Three manuscript/evidence alignment items remain:

1. the V6 RDD manual-review ledger is not yet complete;
2. CrackLS315 has 220 training images but 215 usable non-empty masks; and
3. the 0714 Word file still embeds an older Fig. 5, while this repository
   contains the corrected V6 figure.

See [publication_readiness.json](experiment_data/0714/metadata/publication_readiness.json)
and the [claim-to-source crosswalk](experiment_data/0714/metadata/manuscript_result_crosswalk.csv).
Do not cite this branch as the final data deposit or assign it a final DOI/tag.

<p align="center">
  <a href="experiment_data/0714/figures/final/fig1.png">
    <img src="experiment_data/0714/figures/final/fig1.png" alt="Cross-domain accuracy and hard-background false-positive operating positions" width="92%">
  </a>
</p>

## 0714 quantitative snapshot

Values below are macro means over the 20 off-diagonal source-to-target cells
after averaging three seeds within each cell.

| Method | Cross-domain Dice | Hard-background FP rate |
| --- | ---: | ---: |
| CF-CrackGuard | 0.4297 | 0.00719 |
| Self-training | 0.4352 | 0.01225 |
| CSF-50K | 0.4258 | 0.01633 |

Relative to CSF-50K, CF-CrackGuard changes macro Dice by +0.0039 while
reducing the hard-background FP rate by 56.0%. Relative to self-training, its
macro Dice is lower by 0.00545 while its hard-background FP rate is 41.3%
lower. The evidence supports a false-positive-control claim, not uniform
superiority across every metric or source-target cell.

The complete eight-method macro table is
[macro_8methods.csv](experiment_data/0714/results/main_benchmark/macro_8methods.csv).

## Repository contents

    CF-CrackSynth/
      cf_cracksynth/                 # importable research-code package
      configs/                       # data conversion and smoke-test configs
      demo_data/                     # author-generated toy data only
      docs/                          # protocol, model card, license boundaries
      experiment_data/0714/          # sanitized 0714 V6 evidence snapshot
        metadata/                    # readiness state and manuscript crosswalk
        protocol/                    # splits, manifests, metrics, configurations
        results/                     # main, FROC, RDD, E3, and pair-QC tables
        figures/                     # Fig. 1 and Fig. 3-10 data/scripts/exports
        code/frozen_experiment_scripts/
      tools/                         # user-facing wrappers and smoke utilities

The historical package is retained for stable imports. The exact scripts
frozen with the 0714 run are under
[experiment_data/0714/code/frozen_experiment_scripts](experiment_data/0714/code/frozen_experiment_scripts).
Those scripts expect the full project layout and separately obtained datasets;
their presence is provenance, not a claim of bitwise end-to-end reproduction.

## Evidence map

| Evidence | Public file |
| --- | --- |
| Eight methods × 25 cells × 3 seeds | [run_level_600.csv](experiment_data/0714/results/main_benchmark/run_level_600.csv) |
| Seed-averaged 200 cells | [cell_means_200.csv](experiment_data/0714/results/main_benchmark/cell_means_200.csv) |
| Independent FROC core subset | [core_three_methods_offdiagonal_1620.csv](experiment_data/0714/results/independent_froc/core_three_methods_offdiagonal_1620.csv) |
| RDD2022 75-run stress test | [run_level_75.csv](experiment_data/0714/results/rdd2022_stress_test/run_level_75.csv) |
| Five-variant E3 experiment | [run_level_75.csv](experiment_data/0714/results/mechanism_ablation/run_level_75.csv) |
| Thirty pair-construction routes | [route_qc_30.csv](experiment_data/0714/results/pair_validity/route_qc_30.csv) |
| Figure-to-source mapping | [figures/README.md](experiment_data/0714/figures/README.md) |

The 61.4 MiB uncompressed RDD per-image table is intentionally not committed
to Git history. It remains in the integrity-checked 6.72 MiB full archive and
will be attached to the final data release after the publication blockers are
resolved. Its 30-run provenance is retained in
[per_image_source_manifest_30.csv](experiment_data/0714/results/rdd2022_stress_test/per_image_source_manifest_30.csv).

## Installation and smoke test

    git clone https://github.com/YuyangBaoo/CF-CrackSynth.git
    cd CF-CrackSynth
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements.txt
    pip install -e .
    python tools/make_demo_dataset.py --out demo_data --image-size 96 --overwrite
    python -m cf_cracksynth.scripts.validate_canonical --manifest demo_data/manifest.csv --csv-manifest
    python tools/run_full_pipeline.py --config configs/demo_cpu.yaml --device cpu --dry-run
    python experiment_data/0714/code/verify_github_snapshot.py

The demo uses author-generated toy cracks only and does not produce paper
metrics. Install a PyTorch build compatible with the local CUDA environment
before full training or evaluation.

## Release boundaries

This repository contains sanitized split manifests, numeric tables, frozen V6
scripts, quantitative figure source data, and integrity metadata. It does not
redistribute benchmark images, annotations, crops, masks, overlays,
checkpoints, or other third-party pixels.

Complete quantitative source data are provided for Fig. 1 and Fig. 3-10. For
Fig. 11 and Fig. 12, only sample identifiers, hashes, selection metadata, and
quality-control records are included. Reconstructing those panels requires
separately licensed source datasets and locally generated predictions. Fig. 2
is not redistributed in this data snapshot.

Dataset sources and redistribution constraints are documented in
[Third-party notices](docs/THIRD_PARTY_NOTICES.md).

## Citation and license

Citation metadata are available in [CITATION.cff](CITATION.cff). Author-written
source code is licensed under the [MIT License](LICENSE). The license for
author-owned numeric results and metadata remains subject to final author and
institutional confirmation; see
[LICENSE_DATA_PROPOSED.txt](experiment_data/0714/LICENSE_DATA_PROPOSED.txt).
Third-party datasets and assets remain governed by their original terms.

## Safety and intended use

This software and evidence package are for crack-segmentation research. They
are not a substitute for engineering inspection and should not be used in
safety-critical deployment without site-specific validation.
