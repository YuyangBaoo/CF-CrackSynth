# Which photographs enter the second evaluation?

The [single-view protocol](../one_view/ONE_PROTOCOL.md) was public before acquisition. The [two separate descriptive checks](../follow_checks) were fixed after downloading the concrete archive and before opening images or scoring the follow-up. This is the record of the subsequent mechanical enrollment, posted before inference. The decision remains the one in the original protocol. No trained method was added to the comparison.

* [Le et al., Concrete400](https://doi.org/10.5281/zenodo.21193945). All 379 of 379 full segmentation photographs passed. All have a positive reference. The 99,352,576 pixels include 3,057,524 crack pixels. Use the provider's half-range threshold (gray value above 127) for JPEG annotations. The highest earlier-match cosine among accepted photographs was 0.931022.
* [Rossini et al., pavement distress](https://doi.org/10.5281/zenodo.20040434). We paired every one of the 231 test names before opening any image. C_00831 exceeded the prespecified 0.995 cosine threshold against C_00830 (0.996992). The 230 retained photographs include 186 positive and 44 empty reference images. The 250,831,540 evaluated pixels include 2,484,407 marked pixels. The highest retained match was 0.993670. Treat this panel as a separate stress test.
* Order is lexicographic within collection, concrete first. The comparison index had 15,690 entries at the start. It includes all earlier field inputs, reserves and the earlier project index. No exact duplicate triggered an exclusion. This screen cannot exclude all repeat structures, crops or image reuse upstream.

## Decoding clarification

The original reader halted on two opaque RGBA PNG masks from the pavement archive. The provider describes the masks as binary. Across all 231 test masks every pixel is grayscale and fully opaque. Exactly 40 of 251,652,340 pixels had levels other than 0 or 255. There were 19 such pixels in C_01661 and 21 in C_01662. Each had both 0 and 255 within its 5 by 5 neighborhood. This is consistent with antialiased boundaries. There is no indication of a separate class. The PNG container itself is lossless.

The mechanical wrapper checks those two file and pixel identities, counts levels and applies the already specified half-range rule to those two boundaries. It assigns 19 intermediate pixels to foreground. All other cases, including the concrete evaluation, pass through the unchanged reader. The two manifests and all arrays produced before the original stop were identical on replay. The format report, frequency tables, decision log and subsequent manifests are included here. No images or individual masks are redistributed.

## Verification

Run `python -B study/follow_inputs/verify_roster.py` in the checked-out repository using Python 3.11+. The roster digest is `a46486bcdde6897c26110b64d1eb975082e4978e4d2dfe9593e02691ea07e61e`. This checks the metadata and selection accounting. It cannot certify independence retrospectively. The provider receipts use the client clock.

Using the full computational workspace, the earlier index and the two provider archives, run

```
python make_roster.py inputs one_sources.json one_roster.csv
python format_distress.py inputs/distress/Pavement_Crack_Segmentation_Dataset.zip one_roster.csv distress_native.json
python edge_reader.py c12b762b4c357a3e3fa8ceb68eeb7e24ad352a458c7f2f38a9bdb28adb522993 decoded one_roster.csv inputs new_panels
```

The other scripts in this directory check resolution and produce the two predetermined example records from full predictions. They cannot alter the decision.
