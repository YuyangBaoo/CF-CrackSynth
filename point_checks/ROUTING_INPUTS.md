# Reading the three follow-up surveys

The [follow-up protocol](ROUTING.md) and six weight digests were made public at `point-checks-routing-v1.0.0` before download. The three archives passed their SHA-256 checks. These notes and the [input receipt](seals/routing_inputs.json) describe the resolved formats and image accounting before dense scoring. The receipt includes hashes of the 128-stratum arrays, check coordinates and replies. The appearance-only exclusion history included 17,870 past images, grid hashes of source photographs and 4,884 photographs from the first surveys, including the 41 separate registration cases.

| Collection | Pairs examined | Removed as near matches | Retained | Lots | Check records |
| --- | ---: | ---: | ---: | ---: | ---: |
| DamSegment | 1,500 | 12 | 1,488 | 46 | 190,464 |
| PavementDamagesG-7 | 920 | 0 | 920 | 29 | 117,760 |
| METU concrete | 458 | 199 | 259 | 8 | 33,152 |

All 211 [matches](seals/routing_exclusions.csv) were within their own collection. The [retained ledger](seals/routing_images.csv) has one record per photograph, in scoring order. Natural path order places Easy before Hard before Medium for DamSegment. Natural time order within common prefixes puts stereo views together for Cali. Left and right views with the same stem share a parent (494 parent identifiers). METU identifiers sort numerically. Assign ordered groups by their midpoint to equally spaced lots, keeping each group intact.

* DamSegment v1. Use the segmentation masks. Red in RGB (255,0,0) denotes crack and blue (0,0,255) spall. See the segmentation panels in Figs. 3(c) and 7 of [Gharehbaghi et al.](https://doi.org/10.1016/j.dib.2026.112671). Cross-check each palette against the polygon identifiers in the segmentation archive. Red occurs with ID 0 and blue with ID 1. There were 1,131 red-only, 54 blue-only, 312 mixed and three black-only annotations. Keep all eligible negatives. The detection archive was also inspected to check identifiers. It contains numeric IDs, supplies no image or label to the experiment and is unnecessary for replication.
* Cali v3. Match by basename. Check the seven valid RGB colors in the included metadata. Use either crack color. Other annotated damage, road markings and background are negative. See [Tello-Cifuentes et al.](https://doi.org/10.1016/j.rineng.2025.108946). Pair alignment was checked at 1920 × 1080 pixels.
* METU v1. Read the native JPEG alpha mask in grayscale and split at the midpoint (128). An initial file inspection encountered 179 transposed dimension pairs. Before issuing any checks, read the camera orientation for every photograph. Apply the recorded transform for 179 files with EXIF Orientation 6 and 15 with Orientation 3. All 458 oriented images then matched their mask dimensions. Recompute the exclusion screen and the detector on the oriented photographs. Keep all aligned pairs passing the original image screen. No inferred rotation, interpolation of labels or model-based alignment is used.

The archive readers verify class encoding and registration. The check service reads only the 128 requested bits per retained photograph into the sparse ledger. The map computation takes that ledger, detector outputs and images, without a path argument for reference masks. Every zero-cut estimate is stored with the predictions before dense evaluation.
