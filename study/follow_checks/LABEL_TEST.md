# Which missing labels matter?

This is a separate diagnostic. It has no effect on either earlier primary comparison or pass rule. Its place in the chronology matters. The follow-up models, test identifiers and rules were already public. We obtained Concrete400 and began obtaining the distress archive. We read the provider description, archive directory and Concrete400 text instructions. We had not decoded these photographs or their masks, screened them or evaluated a model on them when designing this diagnostic. We had already inspected the historical results below.

The experiment uses **existing** fits with extra information. Each synthetic training mask consists of the inserted core. Under Direct, pixels outside this mask are labeled negative. A carrier can already contain labeled cracks. Use TUT reference labels only in the following deliberately supervised training controls. These diagnostic models are ineligible for the single-view study. No reference labels from the evaluation collections enter any model. No models are trained or changed in this check.

For each generated input remove negative supervision on exactly the following sets in turn.

* Native omits all labeled existing crack pixels outside the inserted core.
* Random omits the same number of sites chosen uniformly from off-core pixels.
* Shift omits the same number by a circular displacement in the ordered list of off-core sites. It need not preserve two-dimensional geometry.
* Complete retains all supervision and marks the existing cracks positive.

The last control changes the number of positive labels. Random and Shift match the number omitted but can leave some or almost all of the wrong labels. The original Direct control omits nothing. Matched observations have identical source data, updates, rendered pixels and cores. We check the one-edit and two-edit versions separately. Both treated each site as background unless marked, before applying the assigned intervention. No comparison with a proposed method is required.

On the historical transfers, Native exceeded Random on 19 of 20 directions with either one edit (+2.63 recall points) or two (+2.59). The paired results in historical_effects.csv motivated a test of whether this pattern extends to an additional collection. Changes of exposure on visually distinctive regions and of the relative weights in the loss remain possible explanations. This intervention estimates the effect of omitting these specific labels under this training recipe.

Use the same concrete photographs that pass the original protocol. The diagnostic contrast is Native minus the average of Random and Shift, averaged equally over the one- and two-edit versions. Compute each method's R1 from its own scores at 1% pixel FPR on the same sample with the original grid, exact ties and native-area rule. Average the three schedules within each source and the five source means. Use 10,000 shared photograph resamples with replacement and the original stream 918731. Recompute the cutoff for every draw and use a descriptive central 95% percentile interval. Show all five source means, the three schedule means and the six differences Native minus Direct, Random and Shift by stream. Also show Complete minus Direct and Complete minus Native. Positive values of the diagnostic contrast would support the expected direction. There is no new threshold for declaring any study successful.

Repeat the same summaries separately on the fixed distress images, stream 918732, as a stress test. Never pool the two evaluation collections. Preserve reversals and inconclusive intervals. If a collection lacks positive or negative pixels or a predeclared cohort is withdrawn, make no inference for it. Any residual clustering or nonrepresentativeness of the five sources affects this diagnostic as well. Public checksums bind the 120 fits and two Direct baselines before inference.
