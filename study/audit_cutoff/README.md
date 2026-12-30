# Choosing an actual threshold from the same labels

This is a secondary operating rule added after the [restricted verification protocol](../audit_protocol/VERIFY_PROTOCOL.md) and the start of provider downloads. Neither new collection has been scored. The registrations and primary outcomes are unchanged. The rule uses no further annotation. We will store the cutoffs with the other restricted decisions before opening either full-reference evaluation. A public record of this step is distinct from a claim of independent review by a third party.

## Rule

Consider the two frozen rankings and the same union of exposed cells. Keep Direct if the lower paired bound fails to exceed zero. Otherwise choose Paired. Report the two individual methods as well. Let L and U be the restricted lower and upper counts of negative pixels. If the sampling interval is incompatible with observed counts, use the deterministic count bounds instead. A nonempty confidence set has the design guarantee described in the protocol.

Read all of the chosen ranking down to the last **complete** score level with cumulative false alarms at most L/100. This entire part of the ranking has already been queried. Flag nothing if the first score level is too large. Store the logit threshold and use greater than or equal. Apply the rule to this inventory only.

For every admissible negative count B, the realized pixel false-positive rate is at most L/(100B), hence at most one percent. The very next whole score level would violate the limit for B = L, which is feasible. This proves maximality among complete descending thresholds for the same ranking and information. It makes no assertion about disconnected subsets of cells or generalization to other images.

If the chosen prefix contains t positives, the lowest recall compatible with the observations is t/(N-L). At B, the gap to a fractional, full-label cutoff is [T(B)-t]/(N-B). Its numerator is nonnegative and nondecreasing and its denominator decreases. The sharp worst gap is therefore [T(U)-t]/(N-U). These are design-based comparisons to a full-information reference, with all ties treated as declared.

## Comparison

For each of the 15 Paired–Direct matches in each inventory, report the verified threshold, a rule allowing at most one percent of total image area, a conservative area rule allowing L/100 flagged pixels in total and the verified threshold without the random sample. Keep complete ties for all four rules. The latter two controls isolate additional capacity from recognizing true detections and from learning prevalence. Report recall, precision if defined, realized false-positive rates, violations and gaps to the full-reference ROC. The current choice and verification cost apply to a fixed batch of photographs. The target false-positive rate is a study condition, without implications for structural safety.

## Replay

Run `python test_cut.py` with the earlier protocol files in the same working directory. After both restricted runs and before calculating the full metrics, use `python survey_cut.py seal D sealed cutoffs R` for D equal to tunnel and sz, with R denoting the enrollment digest. The program verifies that every score map, prefix identifier, disclosed-cell count and exposed reference vector reproduces the earlier receipt. Repeated passes over identical labels do not add new sites. After obtaining full results, use `python survey_cut.py audit sealed cutoffs checked/reference.json policies.csv`.
