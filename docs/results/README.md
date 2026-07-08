# Result Summaries

This folder contains selected final CSV/JSON summaries from the packaged
CF-CrackSynth experiments.

Included files:

- `baseline_mean_std_by_source_method_target.csv`
- `ours_mean_std_by_source_target.csv`
- `ablation_mean_std_by_cell_variant.csv`
- `ours_vs_best_baseline_by_source_target.csv`
- `verification_summary.json`

The verification summary reports:

- `450` baseline rows across three seeds.
- `75` Ours rows across three seeds and 25 source-target cells.
- Dice wins over the best baseline in `22/25` cells.
- clDice wins over the best baseline in `16/25` cells.
- pixel AP wins over the best baseline in `20/25` cells.

These summaries are evidence artifacts. Reproduce the paper tables by running
the full protocol with the external datasets and exact configs.
