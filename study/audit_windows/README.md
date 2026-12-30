# A fixed count of false windows

This secondary application was specified after the two downloads began and after development checks, before any prediction on either new collection. It changes no rule in the [fixed FPR study](../audit_protocol/VERIFY_PROTOCOL.md). Run it separately after the release of the restricted decisions and the full-mask audit. It does not participate in either stage of the main comparison.

The pixel audit may query a small area yet touch nearly every photograph. A second question uses windows as the unit of inspection. At the same number of empty windows, which update retrieves more windows containing a labeled trace? This is a simulation using released annotations. A window decision does not establish crack severity, the number of defects, inspector accuracy or elapsed review time.

## Ranking and rule

For each of the same 15 Paired and Direct comparisons on CTCD and SZCrack, divide each 256 by 256 score grid into 256 non-overlapping windows of 16 by 16 cells. All these cells have valid native area. Use mean logistic probability as in the previous one-window-per-photo check. Rank all windows in the collection from largest to smallest, breaking ties by ascending image identifier and row-major window number. Labels and later decisions do not affect the ranking. Ask one binary question per window. Does any reference-positive pixel fall inside it?

Allow **five empty windows per photograph on average**, also checking one and six. These are total quotas over an inventory, not per-image limits. They allow multiple windows per photograph. They differ from the older connected-component counts and from the primary one-percent pixel false-positive rate. Consecutive windows can show the same physical defect.

For a total quota F, read until the first empty window beyond F. Count that last query but do not include it in the accepted list. If the inventory ends, keep the whole inventory. The accepted prefix contains exactly min(F, number of empty windows) empty windows. A longer prefix adds at least one more, unless already exhausted. Thus both rankings use identical empty-window counts. The difference in accepted lengths equals the difference in positive windows. Its sign is exact on this inventory without knowing the overall prevalence. No random sample or ratio estimate is needed here.

## Outcomes and verification

Report the difference in positive windows per photograph, unique photographs hit, actual empty windows, and the union of windows read including the last query for each ranking. Also compare reviewing only the first F windows regardless of their status. Report the number of decisions favoring each update and whether the direction changes from a pixel-based comparison. Compute averages over the three runs in each source and give each source equal weight. Do not infer human reading time, confidence on future structures or simultaneous coverage for new photographs. The earlier UK and Concrete400 checks are descriptive.

The window reader exposes binary decisions only. Each pair is independently checked after its restricted counts have been calculated. The program checks logits against the already sealed runs. Exhaustive small-label tests include ties through a fixed stable order, empty classes, too few negatives and zero budgets.

```text
python window_visits.py test
python window_visits.py run windows tunnel sealed R
python window_visits.py run windows sz sealed R
python window_visits.py summarize windows tunnel,sz windows.csv
```

Use the same working folder as for the main study and substitute the published enrollment SHA-256 for R. These simulations have separate label accounts. Joint costs across two different questions must not be inferred by simply taking one cost or adding the two percentages.
