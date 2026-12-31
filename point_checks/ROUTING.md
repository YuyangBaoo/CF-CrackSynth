# Routing 128 replies through eight shared masks

## Timing and question

This is a separate follow-up to the [primary study](PROTOCOL.md) and the [fixed-count extension](FIXED.md). We saw the first external results, including those for the tuned prompt decoder. We developed the routing idea with the original training bank and earlier development images. This record fixes the follow-up before obtaining any of the three new evaluation archives. We have inspected their catalogue descriptions and file metadata. See [archive identities](validation.csv), [six fitted states](routed.sha256), [model](context_fit.py) and [map rules](route_maps.py). We will add readers, inventory and scoring code. No tuning on the new collections. Keep the original comparisons intact.

Can the map use the largest universally auditable set of replies without a dense decode for every omitted stratum? What is the detection benefit of restoring the other replies omitted from the dense context?

### Bound and construction

Use the one-per-stratum design of [FIXED.md](FIXED.md). Consider a model with at most B shared dense masks and a local update. Each query selects one mask by design, independently of the replies. Count support by possible inputs, with arbitrary dependence on any admitted reply. All queries require universal design estimation of missed area. Thus a mask shared by queries from r strata must omit the replies from all r, since each query must exclude its own stratum. Assign one representative query from each of the K strata to its mask. Some mask serves at least ceil(K/B) representatives. To attain support K−1, a query using that mask must have a second route for at least ceil(K/B)−1 replies absent from the mask. Balanced blocks attain this worst-case minimum. With no second route, K masks are necessary in this class. This is a support result for single-context routing, with no claim about hardware latency or arbitrary neural programs.

Here K=128 and B=8. For queries in stratum g, use the mask omitting strata with index g mod 8. All queries in each such block see a shared mask conditioned on 112 points. Sample the mask profile at both ends of each comparison. In the update, 112 check contributions may refine the mask and 15 more from the omitted block can enter directly. Exclude both the location and the answer from the query stratum. Test this invariance by intervening on position and reply in [test_routing.py](test_routing.py).

### Data, checks and references

* Use the damage segmentation archive of DamSegment, PavementDamagesG-7 v3 (Cali) and the high-resolution METU concrete set in that order. Use all partitions and difficulty levels. Preserve the published files. Include the union of longitudinal/transverse (250,50,83) and alligator (61,245,61) classes in RGB for Cali. Keep other identified classes as background. Use binary crack alpha masks for METU and unambiguous crack-specific segmentation for DamSegment. Resolve labels from provider materials, including any explicit mapping between masks and class-labelled annotations. Keep verified negative images. Exclude absent or misaligned pairs and unresolved codes or classes. Do not infer a ground truth crack from a model response. If an entire collection cannot be scored, document the reason without replacing it.
* Use the original screen for matching photographs, including the older exclusion index, the first surveys and the correction bank. Check decoded image and input-grid hashes where available and the dihedral grayscale thumbnail criterion in the main protocol. Use fixed file order within collection. Record exclusions and decisions before scoring. If a panel has no eligible positives or negatives, show counts and applicable rates and omit that panel from rank summaries.
* Use consecutive lots in natural acquisition or filename order, keeping identifiable parent images together. Target about 32 photographs per lot with balanced sizes. Lots measure variability across groups of photographs. They do not identify independent civil assets.
* Use the frozen detector, grid, design probabilities and tie rules from [FIXED.md](FIXED.md). One draw of exactly 128 checks per image with key `interlace-v1|panel|uid|count-128-0`, panel in dam, cali, metu and uid the RGB digest. All three fits (0, 1, 2) and every arm get identical check records. Save identifiers and check locations before replies. Issue only those replies. Seal predictions and estimates before looking at dense outcomes. All scores exclude the checked native pixels.

### Contrasts

The point residual and its refitted ablation use 5,917 added parameters each. The frozen SAM 2.1 Small encoder, source-tuned decoder, original point head and image detector are those of the previous study. The conditional models use the same six-source point bank. At training, hold back a random half or quarter, decode once with the rest, score the held-back queries after removing their own evidence and train for 2,300 updates. Use the same initialization, sampled data, loss and optimization in the two arms.

| Code | Dense prompt decodes | Replies available per query | Role |
| --- | ---: | ---: | --- |
| head | 0 | 127 | Original point corrector with stratum exclusion |
| all | 1 | 128 | Ordinary tuned decoder, map comparison only |
| eight | 8 | 112 | Shared masks alone |
| single | 128 | 127 | Direct tuned decoder omitting one stratum at a time |
| omit | 8 | 112 | Matched update refitted without within-block replies |
| drop | 8 | 112 | Same weights as return, suppress those replies at inference |
| return | 8 | 127 | Proposed correction with within-block replies restored |

The primary follow-up contrast is return minus omit in native-pixel recall at 1% background false-positive rate. Pool counts within each collection and fit, then average fits and collections equally. Report every collection. Give a 95% percentile interval from 5,000 paired lot resamples within collection using [design.py](design.py), retaining all fits together. Do not select a different operating point or a subset of fits. Report other comparisons as secondary, including drop to isolate a pure input intervention, single to assess the cost in recall of sharing and all to show the unrestricted map. Include fixed-rate precision, average precision, zero-cut Dice and false-positive rate and absolute missed-area estimation errors per 10,000 unchecked pixels per lot for all six restricted arms. Use the fixed-count estimate with the same zero cut and average lot errors within each collection and fit. Complexity counts distinct dense prompt evaluations per photograph after sharing the image embedding. The correction itself adds a point update. These counts are not speed ratios.
