# Prospective comparison of two uses of the same prompted mask

## Question and scope

Will one shared prompt context retain more cracks on unseen images while reducing both background pixels and false regions? The test compares the direct mask from a source-tuned SAM 2.1 Hiera Small decoder with a point update using exactly that mask, the same signed replies and the same prior. Both may use every reply. This test concerns reference-simulated checks and prediction on the **unchecked native pixels**. A check is a response at a preselected native pixel. No human timing or autonomous target adaptation is inferred.

This is a follow-up to commit df64bffc3fa4ec2cfd54ed65be7ef654ac4630a3. The choice of a single mask and the operating rule used earlier images. In particular we explored partitions, overlaps, spatial filters and one full context on subsets of Afri, Dense, Fresh and Pave. The shared context improved recall at matched background error and reduced the false-region burden relative to the stitched map. All earlier collections are development or historical evidence for this test. Their original test roles in earlier experiments are unchanged.

## Frozen intervention

* Keep the released image representation, U-MiT views, three source-trained direct decoders and the corresponding three source-trained return heads. The control is the full direct logit, before any update. No target fitting, per-dataset model choice, new losses, ensembles across fits, threshold search on truth or data-dependent stopping.
* Apply point_checks.design.Plan(128,d) with the image hash as before. Independently draw native sites with a total expected count of 128 per image. Use d = 0, 1 and 2 with common sites, labels and excluded pixels. Report each fitted model and draw, then the arithmetic mean of the metrics. Use d = 0 for the withdrawal audit and the heavier diagnostics. A strict fixed-count design has a different estimability condition and does not enter this test.
* The two outputs share one decoder call per image and fit. Supply the prior, coordinates and all signs to the tuned model. Feed its complete mask to the existing head at all queries. Compute key features with the context flag 0 and query features with flag 1. Each key is present in the shared prompt. Retain all signed links. For prediction and scoring store floor(512 times logit), clipped to signed 16-bit range. No removal of small objects in the primary analysis.
* At deployment the control uses logit zero. Within the lot of each image, count unchecked native pixels marked by this control on the other images. For the update use the closest whole score-block count on those same other images, choosing fewer pixels in ties. Use the first descending block reaching the target, or one bin above it for the smaller count. A zero target predicts none. In a singleton lot use zero. This sets an image-specific threshold without using that image's checks to set its own cutoff. Also report both outputs at zero, before any matching.
* For the first draw remove each positive reply including its position in turn, retaining all other replies, also when several lie in a cell. Recompute the shared mask and read both scores at that site, keeping the peer-image cutoff fixed. Weight a miss by (1-p)/p with p the native inclusion probability. All negative terms vanish identically. Record totals without truncation. Compare with reuse of the fitted map at checked positions. For the paired change in false pixels add the change in unchecked marked area to the change in estimated misses. Report signed and absolute errors at lot level against dense counts. This rule estimates counts, not the number of connected regions.

## New collections and sampling units

Before fixing this plan we identified sources from publication descriptions and archive catalogues, counted file pairs and checked the schema of one Xu annotation (polygon with class 1). We did not compute performance, view the new cases for selection, obtain target prompt replies or fit any model on them. The previous pilot and main comparisons did not use these collections. Public source archives were acquired for format and integrity checks. This lock is prospective for prediction and evaluation, not a claim of preregistration of the entire research project.

Primary pixel segmentation surveys in processing order:

* **airport**. Lyu, Yu and Starr, [CrackAirport v1](https://data.mendeley.com/datasets/3v5r2fxf89/1). Use all matching train_images and train_masks pairs, including empty masks. The public description lists 2,226 images. The downloaded catalogue lists 2,262 pairs. Use the archive. Strip the final two underscore-delimited crop coordinates from the image stem to define a parent lot.
* **a12**. Huang et al., [NHA12D](https://github.com/ZheningHuang/NHA12D-Crack-Detection-Dataset-and-Comparison-Study/tree/a6b834ec078629fadad506653efb376ec68e9270/NHA12D_dataset). Use all 80 raw/mask pairs. Ignore the separate model-results folders. Use the four material/view subfolders as lots.
* **xu**. Xu, [Image-PointClouds Multimodal Crack Segmentation Dataset v1](https://data.mendeley.com/datasets/zs3t38sxds/1). Use the 1,000 RGB/JSON pairs only, without point clouds. Use consecutive numeric blocks of 32, starting at 1. These blocks are filename proxies. Do not assume separate structures.

Additional, distinct outcome:

* **brazil**. Passos et al., [Cracks and Potholes in Road Images v4](https://data.mendeley.com/datasets/t576ydh9v8/4). Use all 2,235 RAW and CRACK pairs in the inner archive. Exclude the preview, lane and pothole layers. Group by state, highway and segment (stem fields 2 through 4, 28 groups before screening). The provider specifies regions around whole defects. Analyze as an external region-label stress test, separately from the pixel-delineation mean. Also report the inclusive four-survey mean.

Match by source name. Process in lexical image path order within the indicated survey order. Use native reference pixels, foreground at grayscale 128 or above for ordinary 8-bit white-on-black masks (nonzero for 0/1 encoding). Fill class-1 crack polygons in native coordinates with Pillow, taking the union. Any other schema, encoding or undecodable/misaligned pair will be logged and resolved from format evidence before scoring. Do not exclude hard, small, empty or dense examples.

Use the earlier exact RGB and bilinear 256-grid hashes and the centered 24-square thumbnail similarity screen over the eight orientations (cosine greater than 0.995). Screen the 17,870-entry prior index, the extensions of 4,884 and 2,878 records and accepted images in order. Check the 50,000 synthetic images also by exact byte RGB. Report exclusions. This checks file overlap, not identities of physical structures or pretraining corpora. Use the indicated parent lots as indivisible units for calibration and resampling, independently by survey.

## Measures and decision

Take each survey as a separate target, pooling unchecked native counts within it. Compute metrics within survey, draw and fit before equal-weight averaging. Define improvement as update minus control for recall and AP, control minus update for false measures. Define one false region as an eight-connected component of marked 256-grid cells with unchecked area and no unchecked crack pixel anywhere in that component. Include single cells. Normalize by all retained images including images with no positives.

The decision is conjunctive. Require positive differences for all four summaries.

1. Recall at exactly 1% background false-positive rate (FPR), interpolating across the single boundary tie and including vertical segments.
2. Recall under the peer-image operating rule.
3. Reduction in background FPR under that rule.
4. Reduction in false regions per photo under that rule.

Use the 2.5th and 97.5th percentiles of 5,000 paired within-survey lot bootstrap replicates (point_checks.design.resampling). Keep fits and draws paired. Resample whole operating lots together, so that calibration images travel with each query. Recompute the ROC crossing in each replicate. Report a clear joint improvement only if every lower endpoint exceeds zero. These marginal intervals support an intersection-union decision, not a simultaneous confidence rectangle. Condition inference on the collections and fits. Report survey and fit exceptions and leave-one-survey-out means. Treat a missing class in a whole survey as making its class-conditional metric undefined and precluding the joint claim. Redraw any resample without one of the two classes, report the redraw count.

Secondary checks include AP, recall at 0.5% and 2% FPR, the control ROC convex hull, precision, Dice, area, regions at least four cells in size, rankings under common review allowances of five and six false regions per photo, and error inside the joint five-source background screen. These do not replace any primary endpoint. Count training and inference inputs, predictions and calls, not elapsed times. Report actual counts and all adverse comparisons. Additional analyses will be labelled exploratory.

No scoring of unchecked labels before a dated prediction manifest. Site generation precedes access to reply values. A separate process returns only selected labels to the prediction code. Keep the source checksums, identity and exclusion ledgers, prediction and audit digests and sufficient statistics. Do not redistribute provider photographs, masks or third-party weights.
