# An exact number of checks per photograph

This secondary extension was designed during prediction for the [locked study](PROTOCOL.md), before any dense external scores. It uses the same four primary panels, detector, features, three fitted states and thresholds. We did a single-state feasibility check at 32 readings on earlier development material. This fixed-count experiment uses one distinct draw at exactly 32 and one at exactly 128 per photograph. It adds an operating option for a fixed work order. It does not alter either primary analysis.

## A constraint imposed by the sampling design

Split the native sites into $K$ strata. Draw exactly one site $J_g$ from each stratum $g$, independently across strata. Give each site a positive probability $p_i$ of being the one selected from its stratum. A prediction at unobserved $i$ may be an arbitrary function of replies on a support chosen without seeing the labels. We want to estimate the number of missed unobserved positives, uniformly over binary maps of the reference.

**Maximum universally admissible support.** For this design, an unbiased design estimate can be provided for every such prediction rule exactly when the support at an unobserved site never contains the reply from its own stratum. Consequently, up to $K-1$ replies may inform each prediction. The guarantee concerns arbitrary responses on the allowed supports. A special rule may admit a larger support through algebraic cancellations.

**Necessity.** Suppose the support at an unobserved site $i$ can contain the response from $j$ in its own stratum in a possible draw. Use a rule that leaves $i$ unmarked on this event if $y_j=1$ and marks every other site. The expected missed count contains the product $y_i y_j$ with nonzero coefficient. No sample can observe both. The diagonal argument in [theory](THEORY.md) rules out uniform unbiasedness for this rule. The same conclusion holds for the monotone rule that marks $i$ on that event if $y_j=1$ and otherwise leaves it unmarked, with all other sites marked.

**Sufficiency.** Condition on all draws outside $g$. If the map also uses the location of $J_g$, average the miss indicator for a given $i$ over replacement locations $j\ne i$ in that stratum with weights $p_j$. The result $b_i$ is computable from the other replies. At the one observed $i=J_g$, report $b_i y_i/p_i$. The conditional expectation is the contribution to the expected number missed in $g$. Sum over strata. Our map ignores both location and answer of its own stratum. Its marker $A_i$ therefore gives $b_i=(1-p_i)A_i$ with no replacement loop.

## Implementation and comparison

Sort occupied cells by decreasing total design mass using the Bernoulli proposal. Randomize ties with a recorded key. Send successive runs of $K$ cells through strata in alternating directions. Normalize native probabilities within strata. First draw a cell by mass, then a uniform pixel within it. The base key is the literal string interlace-v1|panel|uid|count-K-0, replacing panel, uid and K by their recorded values. Separate streams govern ties, cells and within-cell draws. A cell belongs to just one stratum, including all its native pixels. No annotation determines an assignment or selection.

For a query in stratum $g$, remove the one contribution of $J_g$ before forming the logarithms. All queries then use $K-1$ replies. Each check helps correct all other strata. For an unmarked indicator $A_i$ and model probability $m_i$ the estimate is

$$
\sum_{i\notin S} A_i m_i + \sum_{i\in S} [(1-p_i)/p_i] A_i(y_i-m_i).
$$

Unlike independent sampling, this readout already omits the inspected reply and its position. Conditional on observations outside a stratum, the coefficient and proxy for every site in it are fixed. Taking expectations over its selected site yields the desired missed count in expectation. This argument also applies to the difference in positive indicators for the updated and original maps. We do not transfer the second-moment formula for Bernoulli draws to this design.

On identical replies compare the $K-1$ rule, a two-fold version using only the opposite stratum parity, the unrestricted learned map, the profile U-Net and the original detector. All methods are scored at the same uninspected pixels. Use the original metrics at 1% false-positive rate and at zero cut. Report missed-area error for both valid designs. On the unrestricted map show in-sample reuse and a residual from deleting each inspected response while leaving the rest of the map unrestricted. These two mimics have no general unbiasedness guarantee. Report all collections and equal-collection summaries without promoting this extension to a primary comparison.

[Exact checks](test_fixed_count.py) enumerate every sample and every binary population for a six-site, three-stratum example. The neural check changes each input and verifies that the corresponding stratum remains unchanged. [Fixed design](fixed_count.py) and [run instructions](fixed_run.py) describe the procedure.
