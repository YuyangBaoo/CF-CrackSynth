# What the point checks can identify

## A two-pixel example

Consider two eligible native pixels on opposite sides of a grid line. If an inspection finds a crack, a corrector marks its neighbour. If it finds background, the neighbour remains unmarked. The table concerns the number of crack pixels missed **among uninspected locations**. One location is inspected uniformly, and no other reply is available.

| Fixed labels | Inspect left | Inspect right | Expected miss |
|---|---:|---:|---:|
| 00 | 0 | 0 | 0 |
| 01 | 1 | 0 | 1/2 |
| 10 | 0 | 1 | 1/2 |
| 11 | 0 | 0 | 0 |

For any audit based on that observation, its expected report has the form $u(y_1)+v(y_2)$. Its sums over the two diagonals of the binary square agree. The target sums differ by one. At least one of four absolute biases must reach 1/4. Reporting 1/4 in every case attains that bound. This small example is a property of the information available to the audit. The actual missed area in a survey must be evaluated separately.

The rule above can occur in the fitted correction network. Supply neutral gray intensity 0.5 and five zero detector logits. Query at row 128, column 128 with the neighbouring check at column 129 using zero-based grid coordinates. For each of the three fitted states, a negative reply yields a negative logit and a positive reply yields a positive logit. The symmetric input gives the same result in the opposite direction. This is a controlled test of the readout, without a field photograph or an assumption about the prevalence of such inputs.

## General observability result

Condition on the photographs, trained parameters and known inspection design. Let $Y$ be the fixed binary vector and $S$ a subset selected independently of its unknown values. A method may use $Y_S$ to change the map. Let $G(Y)=E_S[T(S,Y)]$ for a target such as the missed area of that changed map. A design-unbiased audit requires $E_S[\widehat T(S,Y_S)]=G(Y)$ for every binary population. It need not recover the error for a particular draw.

Expand $G$ in the standard orthogonal parity basis of the binary cube, $\chi_A(Y)=(-1)^{\sum_{i\in A}Y_i}$. Write $G=\sum_A c_A\chi_A$ and $\pi_A=P(A\subseteq S)$.

**Criterion.** Such an audit exists exactly when $c_A=0$ for every subset with $\pi_A=0$.

For necessity, the conditional report for a given $S$, averaged over any additional randomness, depends only on the coordinates in $S$. Its coefficient on any set containing a coordinate outside $S$ vanishes by summing over that coordinate. Average over the design. For sufficiency, estimate each observable basis term by $\mathbf{1}(A\subseteq S)c_A\chi_A(Y)/\pi_A$ and sum. This characterization can require exponential work. The correction below uses local withdrawals instead.

For $k+1$ eligible sites and exactly $k$ checks, suppose the unobserved site remains unmarked when $h(j)=1$, where $j$ is the number of positive checks. Averaging over all binary populations gives the absolute highest-order coefficient

$$
B=2^{-(k+1)}\left|\sum_{j=0}^k(-1)^j {k\choose j}h(j)\right|.
$$

The formula follows by fixing the omitted index, summing over its two possible labels and then over the other $k$ labels. Each possible omission gives the same coefficient. The largest absolute design bias is at least $B$ because no report can have that coefficient. If every omission has positive probability, all lower-order coefficients are observable. Removing only the highest-order term attains maximum bias $B$. For $h(j)=\mathbf1(j<t)$ this reduces to $2^{-(k+1)}{k-1\choose t-1}$, with $1\le t\le k$. The magnitude depends on the rule. A fixed-size design can be adequate for other maps and estimands.

[estimability.py](estimability.py) checks these calculations by exact rational arithmetic and enumeration. It also tests the fitted models on neutral inputs. The higher-count demonstrations put distinct native sites in one map cell to make their geometry exchangeable. They are algebraic examples. The two-site result uses distinct adjacent cells. These diagnostics were developed after fixing the external protocol and before external scoring.

## Estimation with independent inspections

Use independent indicators $I_i$ with known $0<p_i=P(I_i=1)<1$. Let $A_i(S)$ be the indicator that pixel $i$ is left unmarked when $S$ supplies the replies. Let $m_i(S)$ be its predicted crack probability. The target, proxy and residual are

$$
T(S)=\sum_{i\notin S}A_i(S)y_i,\qquad
a_i(S)=A_i(S)m_i(S),\qquad r_i(S)=A_i(S)[y_i-m_i(S)].
$$

Write $S-i=S\setminus\{i\}$ and $w_i=(1-p_i)/p_i$. Compute

$$
\widehat T(S)=\sum_{i\notin S}a_i(S)+\sum_{i\in S}w_i r_i(S-i).
$$

Subtract the target. The error is $\sum_i(I_i/p_i-1) r_i(S-i)$. Conditional on the other inspections, $r_i(S-i)$ is unchanged by the draw at $i$. Thus the expected error is zero even if the probabilities from the neural model are poorly calibrated. The argument treats each reference label as fixed. It assumes that the reply at a requested site agrees with that reference. Independent inspections refer to the random draws, without a requirement that neighbouring cracks be independent.

For the gain in correctly marked area, replace $A_i(S)$ throughout by the updated positive indicator minus the fixed detector's indicator. This audits an area difference at a fixed decision cut. It does not estimate a nonlinear ratio or a test-set threshold.

## Error of an audit when predictions interact

Let $d_{ij}=r_i(S-i)-r_i(S-i-j)$ for distinct observed $i,j$. A design-unbiased estimate of $E[(\widehat T-T)^2]$ is

$$
\sum_{i\in S}\frac{w_i}{p_i}r_i(S-i)^2
+\sum_{\substack{i,j\in S\\i\ne j}}w_iw_jd_{ij}d_{ji}.
$$

The first term follows by averaging the squared centred indicator. For each ordered pair, condition on all other inspections. Each residual is affine in the binary indicator for the other site. Its slope is the difference between the two residuals with and without that site. Multiplying the two error terms and averaging over the two indicators leaves the product of their slopes times $(1-p_i)(1-p_j)$. The displayed ordered-pair sum estimates that quantity using pairs with both replies present. Either the interaction or the realized estimate may be negative. A single squared-error estimate is not a confidence interval.

The fits predict with additive signed evidence. Withdraw the contribution of the inspected site from the sum before taking the logarithm. For the second deletion, subtract a second contribution from the corresponding row. Recompute both the cut indicator and the auxiliary probability at each withdrawal. Check identities remain distinct when two native pixels share a grid cell. For $M$ map cells and $K$ replies, a blocked map uses $MK$ query–reply pairs. The extra audit uses order $K^2$ interactions at the observed sites, with no full-map refits. See [network.py](network.py), [audit.py](audit.py) and [test_audit.py](test_audit.py).

## Related reasoning

The [binary basis](https://assets.cambridge.org/97811070/38325/excerpt/9781107038325_excerpt.pdf) is standard. [Zhang, Sanguiao-Sande and Lee](https://doi.org/10.1177/0282423X241277719) develop design-based prediction and error estimation through sample splitting and averaging. [Wu and Gagnon-Bartsch](https://arxiv.org/abs/1708.01229) give the related leave-one-out adjustment and covariance argument for randomized treatment assignment. Here a reply changes the set marked by the map, and the same draw determines which pixels remain uninspected. That joint target and its efficient implementation motivate the calculation.
