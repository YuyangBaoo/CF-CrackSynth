# CF-CrackGuard 0714 experiment evidence — release candidate 1

This Git-tracked snapshot freezes the quantitative evidence underlying the
0714 manuscript: the eight-method benchmark matrix, cell and macro summaries,
independent target-test FROC data, RDD2022 stress-test operating points, the E3
mechanism experiment, route-level pair-validity checks, and source data for the
quantitative manuscript figures.

## Publication status

The quantitative tables pass the 0714 consistency checks, but this is a
**release candidate, not the final data deposit**. The open items are recorded
in [publication_readiness.json](metadata/publication_readiness.json):

1. complete a V6 RDD human-review ledger or remove/downgrade that manuscript claim;
2. distinguish 220 CrackLS315 training images from 215 usable non-empty masks; and
3. replace the embedded Word Fig. 5 with the corrected V6 figure included here.

The superseded 09_0712 audit ledgers and V4/V5 CF-CrackGuard tables are
intentionally absent and must not be reused as V6 evidence.

## Key files

- results/main_benchmark/run_level_600.csv: 8 methods × 25 cells × 3 seeds.
- results/main_benchmark/cell_means_200.csv: seed-averaged cell results.
- results/main_benchmark/macro_8methods.csv: 20-cell off-diagonal macros.
- results/independent_froc/core_three_methods_offdiagonal_1620.csv: exact
  three-method raw subset underlying Fig. 7.
- results/rdd2022_stress_test/run_level_75.csv: 5 methods × 5 sources × 3 seeds.
- results/mechanism_ablation/run_level_75.csv: 5 variants × 5 cells × 3 seeds.
- results/pair_validity/route_qc_30.csv: all 30 source-target pair routes.
- metadata/manuscript_result_crosswalk.csv: claim-to-file numeric audit.

The full local archive additionally contains the 575,760-row RDD per-image
table. Its uncompressed size is 61.4 MiB, so it is intentionally excluded from
Git history and will be distributed with the final archive after the blockers
are resolved. See
[results/rdd2022_stress_test/README.md](results/rdd2022_stress_test/README.md).

## Third-party data

No benchmark images, annotations, crops, masks, overlays, or other
image-derived panels are redistributed. Fig. 11 and Fig. 12 are represented
only by identifiers, hashes, selection checks, and footer metrics. Licensed
users must obtain the source datasets independently to reconstruct them.

See [dataset_sources_and_licenses.md](metadata/dataset_sources_and_licenses.md).

## Verification

From the repository root, run:

    python experiment_data/0714/code/verify_github_snapshot.py

The verifier checks tracked row counts, split-manifest counts, the claim
crosswalk, blocker state, absence of the large Git-excluded table, and common
secret/path leakage patterns.

## License status

The proposed license for author-owned numeric results and metadata is CC BY
4.0, subject to final author and institutional confirmation. No data license is
asserted by this release-candidate branch. See
[LICENSE_DATA_PROPOSED.txt](LICENSE_DATA_PROPOSED.txt). Author-written code
remains covered by the repository's MIT license.
