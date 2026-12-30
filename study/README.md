# Earlier controlled study of cross-domain crack segmentation

**For the current study, start with the [experiment and download guide](CURRENT.md).** This page documents the earlier controls and their nine figures. The [current six figures](plates/) use the subsequent comparisons.

The [prospective protocol](registration/PROTOCOL.md) fixes a new evaluation of registered partial labels. It keeps the earlier results and the new tests separate. See the [model inventory and verification guide](registration/README.md).

For the versioned data and weights, see [the download guide](DOWNLOADS.md). For a new calculation use a separate working directory.

## Ways to check the work

| Question | Starting point | What is required |
|---|---|---|
| Can I recover the main comparisons? | Run `python -B study/check.py` from the repository root. | Standard Python 3.11 or later |
| Does correct correspondence change the result? | Run `python -B study/diagnostics/check_tables.py` and see the [matched comparisons](diagnostics/rep/report/correspondence.csv). | Standard Python 3.11 or later |
| How can I redraw the nine figures? | [Drawing programs and measured examples](figures/) at tag figures-v1.2.0. | Git checkout for Figs. 2–4. Archives 16, 25 and 27 plus provider inputs for the full set. |
| Are the two examples representative? | Run `python -B study/figures/budget_groups.py study/records` and inspect [the parent counts](figures/budget_groups.csv). | NumPy and a Git checkout. Use archive 16 for per-fit checks. |
| Does treating the halo as background affect the comparison? | Run `python -B study/halo/report.py study/records` and see [the design and results](halo/). | Standard Python and a Git checkout. |
| How often do gains accompany more false positives? | [Photograph counts](figures/photo_counts.csv) and [verification](figures/photo_counts.py). | Archives 16, 25 and 27. No images or GPU required. |
| Can I rerun the four image cases? | See the [illustration and model walkthrough](diagnostics/). The six plotting scripts there record the original layout. | Archives 16, 25, 26 and 27 plus authorized inputs. |
| Can I recover a training pair? | In `study/records`, run `python -B replay_pairs.py inspect`, then follow [the pair guide](records/PAIR_REPLAY.md). | One licensed donor annotation, one target photo and the listed Python packages |
| Can I refit the models or inspect the split? | Start with the [path and hash map](records/catalog/CPENG9187-INDEX.csv), [environment](records/requirements.txt) and [reconstruction guide](records/RESTORE.md). | A separate working directory, authorized inputs and compatible hardware |

The Git snapshot is a compact, byte-checked selection of the numerical records. Use the complete study archive for commands that take the full set of individual histograms or resampling records as input. Avoid writing files inside the reference directory. A new calculation is distinct from verifying the stored run.

## How the comparisons are constructed

Each row of a model file identifies the source, the target, the training seed and the arm. A fixed source model can be reused across targets. Count each transfer as a comparison on its own data, with three paired outcomes per arm. Average those outcomes, then give each source to target direction equal weight. The five external sources all see the same external photographs.

| Code in the records | Meaning |
|---|---|
| `anchor` | Unchanged source model |
| `replay` | Source training continued for the same update budget |
| `H` | Negative supervision on the selected windows |
| `H_edge` | Double negative weight on the designated edges |
| `v6_unlinked` | Same windows, negative weighting, edited images and inserted labels as paired training |
| `v6` | Add exterior consistency and a score margin on the inserted core |
| `st` | Confidence-gated pseudo-label reference |

The two paired terms operate on the predictions for a common scene. Their total effect includes regularization of the score distributions. The [permutation controls](records/link_control.py) examine how much depends on pairing positions. The [edit controls](records/edit_control.py) separate the extra pass from the image and label changes.

## Follow a number to its inputs

| Scope | Record | Interpretation |
|---|---|---|
| Development | [45 evaluations](records/dev/grid.csv) and [one selection](records/dev/selection.json) | Cap and fusion weight are global. Among settings within 0.001 recall of the maximum, choose the smaller cap and then the smaller weight. |
| Previous target exposure | [Earlier search and scoring](diagnostics/rep/history/selection.json), [60 historical fits](diagnostics/rep/history/historical_fits.csv) and [earlier TUT assessment](diagnostics/rep/history/tut_prior.csv) | The earlier estimates are retained only to explain the choice of a new validation procedure. |
| Historical transfers | [A](records/analysis/A/model.csv), [B](records/analysis/B/model.csv) and [A intervals](records/analysis/A/paired.csv) | A uses regrouped real data. B is conditional on archived mixed training. |
| Mixed training | [Matched sources and screens](records/analysis/mix/model.csv) | The first character of the combination names the starting model and the second names the bank construction, with A for real-only and M for matched mixed. |
| Released segmentor | [U-MiT outcomes](records/analysis/xfer/model.csv) | The same public starting weights are used across directions. The released generator is not retrained. |
| Region budgets | [Matched comparisons](records/analysis/exact/record.csv) and [direction means](records/analysis/exact/direction.csv) | Equal integer false-region counts per comparison. Some attainable allowances fall below the named cap. |
| First CiF panel | [Decisions](records/analysis/C/decision.csv) and [individual scores](records/analysis/C/model.csv) | Two linked-loss comparisons and three probe comparisons. Each family requires every corresponding lower 99% bound to exceed zero. |
| DeepCrack | [Planned contrasts](records/analysis/D/planned.csv) and [scores](records/analysis/D/model.csv) | A later replication with a distinct protocol. |
| Additional CiF sample | [Cell allocation decisions](records/analysis/E/decision.csv) | A different outcome, defined by the chance of reaching a positive photograph under a specified review budget. |
| S2DS | [All 743 files](records/s2ds_743.csv) and [44 restored files](records/s2ds_difference_44.csv) | Retain the crack channel in mixed-defect annotations. |

### Post hoc checks

The [diagnostics directory](diagnostics/) has tests for the exact cost identity, crossed operating thresholds and training-window controls. Read [the case guide](diagnostics/CASE_RECORDS.md) for the scope of the reconstruction.

| Question | Measurement |
|---|---|
| Which records establish the order of tests? | [Machine events and links](diagnostics/rep/report/test_order.csv) and [overlap counts](diagnostics/rep/report/cif_identity.csv). The times are internal records. |
| What varies across runs? | [All three seed estimates plus each source omission](diagnostics/rep/report/by_seed.csv). Differences are fractions, so multiply by 100 for percentage points. |
| What changed at a common false-region count? | [Matched counts and true positives](records/analysis/exact/record.csv) and [transfer means](records/analysis/exact/direction.csv) |
| What does a penalty add after insertion? | [Scores by model](diagnostics/rep/report/spatial_values.csv) and [paired contrasts](diagnostics/rep/report/spatial_contrasts.csv) |
| How close are the observed costs to their attainable minima? | [Fixed-score bounds](diagnostics/rep/report/bounds.csv) |
| Does replicated padding change the result? | [Remove small photographs and rebuild the banks](diagnostics/rep/report/padded_by_source.csv) or [restrict the loss on identical inputs](diagnostics/rep/report/masked_by_source.csv) |
| How much of an operating change comes from the source cutoff? | [Historical transfers and replication](diagnostics/rep/report/grid.csv) and [first CiF panel](diagnostics/rep/report/threshold.csv) |
| How does a fixed workload change reach and capture? | [Cell allocation checks](diagnostics/rep/report/allocation.csv) |
| What changes between devices? | [Server CPU](diagnostics/rep/data/portability.json) and [desktop CPU](diagnostics/rep/devices/desktop.csv) compared to the reference GPU |

### Units and limitations

A value such as 0.32620 is a fraction. Multiply by 100 to express it as a percent. A subtraction of fractions multiplied by 100 gives percentage points. The threshold named in a source-calibrated column is usable without target labels. In contrast, a target ROC comparison at 1% background false-positive rate is an evaluation with labels. Region counts, review cells and pixel rates answer different questions.

The fixed plans contain local timestamps, file hashes and historical study identifiers. They establish internal consistency without independent timestamp certification. Original inputs may have separate restrictions on access and redistribution. See [the data sources](records/RESTORE.md) for details. The [IBM CiF license](licenses/CDLA-Permissive-2.0.txt) accompanies the derived CiF records.
