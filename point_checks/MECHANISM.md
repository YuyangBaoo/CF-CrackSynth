# What the refit changes

This exploratory analysis follows outcome inspection. It uses the three existing follow-up surveys and no new test set. Its origin is the difference between two contrasts in [the original comparison](ROUTING.md). The three-survey gain over the separately refitted ablation was 1.707 points of recall. Restoring the same 15 replies at inference with the fitted weights held fixed yielded 0.136 point. These questions do not change any model selection or the recorded tests.

1. Separate the training rule from the test-time inputs. Cross each of three training rules with each of three input rules at eight masks. Use the same fitted states for the original and restricted models. Add one matched source refit per seed, using class totals for the held-out block. Keep all positions, profiles and the total number of additional positives. Replace the indicator for each additional answer by the mean of those **other** available answers, after excluding the query group. This gives the exact mean of the class evidence sums over all permutations of the additional answers before the nonlinear readout. It preserves overall crack frequency but removes which sign belongs to which location. The other 112 replies and the eight dense masks are unchanged. The two other rules suppress the additional responses entirely or use their true assignments.
2. With the original weights, compare two, four and eight shared masks for the full, refitted-without-replies and raw-mask rules. This changes how many of the 127 permissible responses reach the prompt decoder and how many are supplied through the update. Two and four reflect the proportions used in source training. The original choice was eight. Retain it for the main comparison.

Use the existing 128-point draws, all photographs, three fitted states and original scoring definitions. For each arm pool native counts within surveys before equal averaging. Report every cell, rank metrics and fixed-cutoff errors. Reproduce all available original cells and check agreement before interpreting any additional result. Do not select a new primary contrast or change the deployed weights.

## Results on the original draws

| Training evidence for the omitted block | Omit at inference | Counts at inference | Located replies at inference |
|---|---:|---:|---:|
| Omit | 75.98 | 75.92 | 75.96 |
| Counts | 76.84 | 76.77 | 76.88 |
| Located replies | 77.55 | 77.44 | 77.69 |

These are equal-survey means of recall at 1% pixel false-positive rate. Read the first column down to hold the 112 visible inputs constant. Training on counts adds 0.864 points with paired 95% interval [0.564, 1.140]. Training on located answers adds 0.707 points [0.453, 0.962] over counts. Now read the last row from the first to the last column. Restoring the 15 answers at inference adds 0.136 [0.123, 0.156]. This is one path through the table. Other decompositions depend on the order of the interventions.

| Shared masks | Additional replies available per query | Raw masks | Omit at training and inference | Located at training and inference |
|---:|---:|---:|---:|---:|
| 2 | 63 | 73.29 | 74.22 | 76.61 |
| 4 | 31 | 74.82 | 75.54 | 77.40 |
| 8 | 15 | 75.33 | 75.98 | 77.69 |

See [the report program](mechanism_report.py) for the fit-specific results, audit errors and paired comparisons. The class assignment control has a separate [enumeration test](mechanism.py). It explicitly averages the permutations on a small example and checks invariance to the group’s own reply.
