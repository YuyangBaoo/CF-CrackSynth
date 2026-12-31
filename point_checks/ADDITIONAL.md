# Data handling and additional diagnostics

This note records decisions made after downloading the files and **before any external outcome scoring**. The primary questions, fitted states, sample keys and comparisons are in the [original lock](https://github.com/YuyangBaoo/CF-CrackSynth/tree/point-checks-lock-v1.0.0/point_checks). The tests below remain secondary, regardless of direction.

## Registration and grouping

We reconstructed the records from the provider archives at the versioned URLs. COCO crack class 1 is the union of polygons in AfriCrack. In MDMCS the native class raster has index 1 for crack, verified against single-class LabelMe entries. A polygon in AeroCrack-Seg is class 0, grieta. We use nearest integer native vertices with coordinates clamped to the image. Ten aerial records lacked the polygon file. We excluded these records before selecting the lexicographic variant of each remaining parent, in test, validation, training priority order. Only two aerial parent names lack any usable variant. Empty files and missing files have different meanings.

For AfriCrack, take a continuous camera run as timestamps with gaps of at most two minutes on the same day under a common filename prefix. Group related video frames by video identifier and dated messenger images by the dated prefix. For the aerial collection use the seven named flight or road series. The other records lack explicit parent IDs after variant selection. Lot sizes and identities are retained. As a sensitivity to possible neighbourhood dependence, keep providers' contiguous file order within each partition in groups of approximately 32 photographs in place of hashing photographs for DenseCrack, Fresh Concrete and PaveCrack1300. Keep the camera grouping for AfriCrack. Recompute the two primary contrasts with that grouping.

For DenseCrack, 40 of the 512-square images have 256-square masks, and one has a 2,000-square mask. The archive does not document the registration transform. We separated these 41 pairs before scoring. For an added sensitivity treat the whole square of each photograph as corresponding to the whole square of its mask. Draw and score at the mask resolution, including the same exclusion screening and merging retained additions into the smallest existing lots. Report the merged result alongside the main cohort.

| Panel | Listed | No label file | Other variants | Resolution | Image matches | Retained | Lots |
|---|---:|---:|---:|---:|---:|---:|---:|
| AfriCrack | 1000 | 0 | 248 | 0 | 7 | 745 | 23 |
| DenseCrack | 510 | 0 | 0 | 41 | 7 | 462 | 14 |
| Fresh Concrete | 659 | 0 | 0 | 0 | 0 | 659 | 21 |
| PaveCrack1300 | 1300 | 0 | 0 | 0 | 1 | 1299 | 41 |
| AeroCrack-Seg | 1300 | 10 | 792 | 0 | 0 | 498 | 7 |
| MDMCS | 1200 | 0 | 0 | 0 | 20 | 1180 | 37 |

## Further questions about the method

1. Does the magnitude of the available evidence matter? Force the two masses for each head to sum to a constant, maintaining their ratio. Use 64 as the middle training budget and 1 as a unit-mass sensitivity. Apply normalization immediately before the unchanged logarithm and readout, with zero mass when no check is available. Refit the same networks on the same source draws with the same losses, steps and seeds. Compare on the common first 128 draw. This targets evidence aggregation, independently of the kernel ablations in the original protocol.
2. Do the gains extend to very few observations? Apply the fixed fitted models at eight expected observations per image on the primary collections. Use the same location law, draw keys 0, 1 and 2 and all three fitted states. Keep draws with no observed positives and images with no observations. Report the map, audit and matched guidance results as a lower-effort stress test.
3. Which cracks survive a conservative background screen? Use each of the five earlier real-source teachers (seed 0), taking the aligned maximum across four reflections and 512-square bilinear interpolation. Exclude pixels within five four-neighbour steps of a score at least 0.10 and accept only scores up to 0.05. Accept a map cell only when all four children pass. Measure reference contamination both per teacher and for the five-way intersection. Count the area recovered at zero cut and false alarms inside the intersection on the first 128 draw, excluding sampled sites, for the fixed detector, learned correction and matched profile U-Net. Retain individual and group counts for sparse or empty intersections.
4. For each primary photograph compare the area recovered and background flagged at a zero cut, recording within-image changes and blank images. Summarize lengths in image coordinates only when a pixel metric defines them. Show the direction of change in every collection and retain difficult examples. Include a near-tie diagnostic for fivefold residuals, which need not produce a large error.

The extra experiments share the published detector states, native references and scoring conventions. No result from these diagnostics will select the main method, replace a primary control or change the primary intervals.
