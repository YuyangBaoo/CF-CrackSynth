# Verifying model changes from partial labels

We used existing annotations to simulate asking for labels. The photographs and model rankings are fixed. The method compares interpolated recall at a pixel false-positive rate of 1%. A second procedure selects a whole score level. Use names **tunnel** for CTCD, **sz** for SZCrack, **union** for Paired and **union_self** for Confidence. See the [initial protocol](../audit_protocol/VERIFY_PROTOCOL.md), [supplementary cutoff rule](../audit_cutoff), [window comparison](../audit_windows), [image record](../audit_inputs) and [public decisions before scoring](../audit_decisions).

The [earlier field study](../primary) and [one-view study](../follow_result) keep their original criteria, including the missed targets. These later observations verify decisions about existing models. They establish no general improvement from paired training.

## What was read, and when

1. We froze the survey protocol in commit `221d54a`. The whole-score rule followed in `30a80f7`, then the enrollment and the window rule in `8e514a3`. File checks and preparation decoded masks to implement a restricted software reader. This simulation had no third-party custodian. The [reader](../audit_protocol) delivered counts for ranked cells and individual labels for 2,048 pixel addresses drawn uniformly with replacement per collection. Each queried cell was charged in full.
2. [Commit c463c31](https://github.com/YuyangBaoo/CF-CrackSynth/commit/c463c31f13a8c5d696fe729eafea989c9b0b1196) recorded the restricted choices and threshold results. The SHA-256 of receipts.json was `cff9a19e9aff3c7f449d4e880817318c23b7d6e7fa6ef140d2a58cae0093882e`. The **full** filename in that commit describes the entire image inventory at restricted access.
3. After that record was public we computed full-mask metrics, checked that the original score hashes were reproduced and compared decisions. The **checked** files add full-reference columns to the same rows. The block check is a separate experiment using disjoint inspect and later blocks. Two retrospective checks, the U-MiT and estimated-count threshold diagnostics, followed full access.
4. The full-score records contain 512 model-by-collection results plus the separate block roles. A released pretrained network evaluated at one unchanged state counts only once per collection. Hash checks compare the actual rankings used at both stages. The study makes no claim about an unknown future photograph or the population of structures.

## What happened

| Fixed survey | Eligible images | Correct primary decisions | Paired wins | Mean change in R1, pp | Median/max area per pair, % | Union area for 15 / 90 pairs, % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CTCD | 292 | 15 of 15 | 13 | +2.903 | 1.67 / 2.02 | 10.83 / 17.05 |
| SZCrack | 1,407 | 15 of 15 | 4 | −0.421 | 2.00 / 2.27 | 8.07 / 11.80 |

All 30 primary intervals covered their full-mask gains. The intervals cleared a half-point margin in either direction in 14 tunnel and eight bridge comparisons. Across all 180 comparisons, 178 signs were issued, two were deferred and all 180 intervals covered. Comparisons share photographs and models. A simple plug-in count also got all 180 signs right. It gives no interval, and in the retrospective whole-threshold check its realized FPR slightly exceeded 1% on all 60 rankings. Both rankings in one survey share the prevalence sample. These exceedances are dependent. Every primary comparison touched every image. The area figures measure exposed labels. Annotation effort was not timed.

Applying an inspection-block decision to other photographs gave one wrong sign on SZCrack. At five empty windows per photograph on average, the direction changed relative to the pixel result in seven of the 15 SZCrack comparisons. The two units have different consequences for inspection.

## Local verification

Use a clean checkout or a source archive of [survey-verification-v2.0.5](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/survey-verification-v2.0.5) or later with standard CPython 3.12, assertions enabled. From its root, the first two checks need only the standard library.

```text
python -B study/audit_decisions/verify_choices.py
python -B study/audit_results/verify_results.py
```

The second program checks all original fields against the public decisions for 180 cases and 30 block choices, connects the results to compact per-model references and checks the main claims. For a deeper replay, install NumPy, SciPy and Pillow, then place the six [release assets](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/survey-verification-v2.0.5) listed in [SCORE_ASSETS.sha256](SCORE_ASSETS.sha256) together in a folder. Leave them compressed.

```text
python -B study/audit_results/verify_results.py --assets PATH_TO_ARCHIVES
```

This checks SHA-256 before extraction in a fresh temporary directory. The program regenerates the estimates from count curves, full-score records and paired resampling arrays. It verifies the sealed decisions, the descriptive scores and all threshold and window tables. The replay starts at the recorded numeric observations. Recomputing the scores from photographs requires the provider datasets, frozen weights and procedures in the [protocol](../audit_protocol) and [input instructions](../audit_inputs). No provider images or spatial labels are in the six archives.

| Release asset | Contents |
| --- | --- |
| restricted15.zip | Censored count curves, observation receipts, decisions, whole-score choices |
| main16.zip | Full metrics for primary models and separate inspect/later roles |
| more16.zip | Additional model results, U-MiT comparisons and original reference tables |
| windows16.zip | Window-level results at 1, 5 and 6 empty visits per photograph |
| op16.zip | Post hoc cutoff counts for the fixed sample and a binomial sensitivity analysis |
| strong16.zip | Post hoc U-MiT count curves and comparison records |

## Reading the tables

* [checked/full.csv](checked/full.csv) contains percentage points for differences and bounds. The first method is Paired against Direct, Shuffled, Hard or Confidence, and Single against Direct-1 (single) or Paired (replacement). A decision of +1 favors the first method, −1 the second and 0 defers. The hit control combines bounds at opposite endpoints. The shared method evaluates both rankings at every candidate common count. The [summary](checked/full_summary.csv) includes the principal criterion per survey, deferrals, errors, area, margin calls and policy regret. The [inspect summary](checked/inspect_summary.csv) includes later-block outcomes.
* [all_scores](all_scores) holds per-model and aggregated percentages as fractions in the score tables, percentage-point changes in contrasts, and 128 random whole-photo draws per matched primary pair. The full-reference block intervals describe variation over resampled filename groups conditional on the fitted models. The partial-label bounds instead use random pixel addresses within fixed surveys.
* [policies.csv](policies.csv) gives four preregistered whole-level rules with FPR, recall and precision in percent. The quota-area rule uses the conservative count limit for all flagged pixels. The bare rule omits random probes. [cutoff_diagnostic.csv](cutoff_diagnostic.csv) adds the point estimate after full scoring and gives binomial sensitivity calculations using the prefix-only feasible range.
* [windows.csv](windows.csv) reports the number of visited windows and the change in positive visits. [umit_diagnostic.csv](umit_diagnostic.csv) concerns 120 retrospective comparisons on U-MiT. [audit_example.py](audit_example.py) selects the CTCD illustration after evaluation by median total queries, then lower median queries per frame, using no performance score. It requires the provider files and the exact inference environment.

The [method and data references](../audit_protocol/VERIFY_PROTOCOL.md) identify the two providers. Their conditions apply to the original data.
