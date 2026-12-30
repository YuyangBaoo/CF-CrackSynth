# Additional checks specified after file assembly and before scoring

The design, fitted primary networks, two registered contrasts, weights, intervals and decision rule in the first timestamp remain unchanged. The checks here diagnose sensitivity. None can rescue a failed criterion or select a different method. The team has inspected earlier retrospective comparisons and label summaries for the four new collections. At the time of this record no network has scored a new evaluation panel in this study.

## Could a few photographs drive the contrast?

The supplied files identify photographs. Several may show the same structure. In the two primary collections we will remove each photograph in turn. Within each retained set, locate the 1% false-positive cut again using unrounded logits, including the registered fractional treatment of a tied group. Use identical omissions across all fitted networks. Record the exact range of each contrast over these omissions. This is a deterministic diagnostic conditional on the fitted networks.

Also bound every possible common deletion of up to ceil(0.01 n) and ceil(0.05 n) photographs within a collection of size n. These are sensitivity budgets. Neither is a statement about how many views one structure provided.

Consider one model on one collection. Traverse ordered score bins from highest to lowest. For photograph i let F_i(j) be the cumulative number of negative reference pixels flagged through bin j and N_i the total number of negatives. Set

    e_i(j) = 100 F_i(j) - N_i .

A retained set exceeds a 1% false-positive allowance exactly when its residual sum exceeds zero. For any fixed bin, the maximum remaining sum follows by removing up to k most negative residuals and the minimum by removing up to k most positive residuals. Both functions are nondecreasing because each retained-set sum is nondecreasing. Let a and z be the first bins with strictly positive maximum and minimum, respectively. Every admissible retained set first exceeds the allowance somewhere from a through z. Thus every positive reference pixel before a is selected, and none after z is selected. Discard all of bin a for a lower count and include all of bin z for an upper count. This bracketing is conservative. Every point estimate and every single-image deletion uses exact logits.

For each photograph, subtract the comparator's upper possible count from the proposed model's lower possible count. Average the difference over the 15 fixed fits to obtain d_i and denote the reference-positive count by P_i. A lower bound on the retained contrast is the smallest ratio of retained sums of d_i and P_i. For a candidate value t, the smallest sum of d_i - t P_i follows by dropping up to k largest positive terms. Bisection gives the bound. Reverse the upper and lower counts and maximize for the other endpoint. A shared retained set across methods is required. Multiple bounds may be attained by different deletions, so these are outer limits. All sets considered retain both reference classes. This calculation supplements the simpler fixed-decision check for NCCD-PF. Site independence and site-level uncertainty remain unknown.

For the 90 primary model-by-collection scores we will independently sort all raw score cells, account for native pixel counts in each tie, and check all three ROC operating points against the registered evaluator. We will check exact AP against the published bounds and measure the effect of binning. The reference sort in sorted_area.py is independent of the histogram search. This numerical check leaves the ranking endpoint and inference unchanged.

The routines in omit_photos.py have an exhaustive small-grid check against an independent enumeration of raw-score decisions. Run it with NumPy and the initial registration directory on the module search path. The script rescore_fields.py requires a match to each original prediction digest before it writes secondary results. The LSU camera calculations recompute the ranking cuts separately inside each group. They retain the identical source-selected operating cutoff.

## What does the soft agreement penalty add?

No further prospective training or method selection is introduced. On previously accessed transfer tasks only, include a dependence check alongside the component controls in the first protocol. The usual equality penalty scores the two Bernoulli outputs p and q by product probabilities. The true joint distribution is unknown. Among all joint distributions with these marginals, the largest possible mass on (1,1) is min(p,q). This same choice maximizes the total probability of agreement and simultaneously minimizes each direction of contradiction. The agreement score is then 1 - |p - q| and the two contradiction scores are max(p - q,0) and max(q - p,0). For coincident soft predictions these impose zero disagreement cost even at p = q = 0.5. Both conventions coincide on binary predictions. They differ in their treatment of uncertain pixels.

Check this variant both with and without registration using dependence.py. Also evaluate the confidence-free cosine and squared-difference controls in additions.py. These diagnostics have no part in the primary architecture, weights or interpretation of the prospective criterion. A gain over shuffled predictions need not establish that coupling itself is useful relative to a prediction-only confidence term. The latter comparison is explicit in the initial registration.

## How close is the registered loss to its smallest possible value?

On exposed data only we will additionally preserve the second prediction wherever either core is present and permute its values on U alone, separately by photograph. This more restrictive control preserves even the distribution of confidence on U. A local version also fixes the 16 by 16 block. An ordered control pairs the smallest probabilities on U together, then the next smallest and so on. With ties it uses row-major order. The ordered control sees marginal ranks and has no need to know the native crack mask.

For s(p,q) = pq + (1-p)(1-q), a two-item exchange gives

    s(p1,q1) s(p2,q2) - s(p1,q2) s(p2,q1) = (p2-p1)(q2-q1).

With both lists increasing the right-hand side is nonnegative. Matching in order minimizes the summed negative log agreement by repeated exchanges. Both directional contradiction sums also attain their minima under this very same assignment, since both subtract the sum of pq from a fixed marginal sum. The hit and miss sums stay fixed. Each ratio loss is nondecreasing in its contradiction sum, and the positive core terms are fixed. Thus matching in order minimizes the entire objective over this class of permutations. Reversing one list maximizes it. This argument uses a standard rearrangement principle for fixed marginals. The application here concerns all terms of the specific loss jointly.

We will check these endpoints by enumeration, compare the enrolled loss with both ends of this range on the earlier training pairs, and assess refitting under these controls on the older transfers. These diagnostics, devised after inspecting historical fits, have no role in the prospective evaluation. A fit achieving the smallest loss for fixed score lists need not improve detection on different images. The original Shuffled control uses the broader class of B-preserving permutations and can move a value in or out of U. Its performance comparison remains unchanged.
