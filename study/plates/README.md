# Rebuild the six figures

Run in a complete checkout, from the repository root. This step draws the figures from saved counts, score grids and query locations. No training, GPU, network access or automatic downloads are required for rendering. The Git tree contains neither provider photographs nor copies of their full reference masks.

Use Python 3.11 or later with NumPy, SciPy, Pillow, ReportLab and PyMuPDF (importable as `pymupdf`). Keep assertions enabled. By default the renderer uses Times New Roman and Arial from `C:/Windows/Fonts`. For another installation set `CP_FONTS` to the folder with the eight files named in [graphic.py](graphic.py), or `CP_LIBERATION` to a folder with the regular, bold, italic and bold italic Liberation Serif and Sans TTFs. Font substitution can affect line lengths. Font files are not distributed here.

```sh
# Check the drawing inputs and generate three figures with no provider files.
python -B study/plates/build.py 2 3 4

# Set the paths below for all six figures or run a subset by number.
export CP_DIAGNOSTICS=/path/to/diagnostics
export CP_MASONRY=/path/to/masonry-archives
export CP_CTCD=/path/to/CTCD
export CP_OUT=/path/to/empty-output
python -B study/plates/build.py
```

In PowerShell use `$env:CP_OUT = 'C:/path/to/empty-output'` and the equivalent assignments for the inputs. The default output is `current-figures` in the current directory. Each PDF is 504 points wide. The scripts check the placed resolution of image objects, embed font subsets and write numerical checks for selected examples. PDF metadata may differ across builds.

| Figure | Question and selection | Required input |
| --- | --- | --- |
| 1 | How often does a teacher treat a labeled crack as background? The example uses the CrackTree260 network on crop 330 of the CiF check. The chart uses all five teachers. | `CP_DIAGNOSTICS/cases/audit_crop.npz` from the earlier [diagnostic replay](../diagnostics/README.md). With the specified record archive and authorized test shards, run `python -B rep/teacher_case.py "$CP_RECORDS" "$TEST" cases` in the extracted diagnostics directory. |
| 2 | What can be inferred from a pair of insertions? The CrackLS315 network scores the original CFD 094 image and both edits before updating. The two colored cores are shown over the unedited score for orientation. The inputs to the network contain only processed image intensities. | [Three score grids and two generated cores](data/carrier_maps.npz) |
| 3 | Where do the two models disagree at a 1% survey false-positive rate? The white points are detections by either model. For each previously illustrated transfer, the two close-ups classify detections at the same locations in the outlined square. | [Historical scores and cutoffs](data/historical.npz) and [local classifications](data/local_calls.json) |
| 4 | How does the difference vary by training collection and run? Minima and maxima in the first two panels have a different meaning from the resampling intervals in the third. | [Field results](../primary/) and [group checks](../evidence/groups/), both in the checkout |
| 5 | What do a gain and a loss look like? The two masonry frames use the median gain and median loss within the specified comparison. The crops emphasize changed crack decisions. | Set `CP_MASONRY` to the directory containing unmodified `masonry_crack_images.zip` and `masonry_crack_masks.zip`. |
| 6 | Is the direction of a change identifiable before complete scoring? The frame is the median by query count for comparison 3_2. The curves describe all 292 frames. | `CP_CTCD/train/1619-8.bmp` and `CP_CTCD/trainannot/1619-8.bmp`. The original archive layout and digest-named files also work. |

## Checking the examples

For Fig. 2 we chose the largest intersection of known insertion cores among the 12 pairs using CFD 094 in the destination-specific run (CrackLS315, seed 0). This rule uses only edit geometry. Array index 371 has 185 overlapping sites. The first five panels show rows 36 to 235, columns 28 to 227, using zero-based indices. The last shows the overlap in detail with counts for the entire grid. White arrows point to column 185, row 131, outside the support of both edits. The reference was withheld from the network. Of 606 labeled crack pixels, 578 were outside both cores. On 156 of these pixels, both edited views scored above 0.5. Seventeen labeled background pixels outside both cores also passed this diagnostic. It is an illustration of the loss, not a survey threshold.

For Fig. 3 we used the original examples from CRACK500 and CrackTree260. Direct and Paired used the common TUT carriers, seed 1 and survey-specific ranking cutoffs. No scores tie the boundary on either frame. We report the first 64 by 64 square in row-major order maximizing the number of labeled crack pixels where predictions differ. Counts in these selected details do not estimate average performance. For each box the numerical record contains local indices only for true positives of at least one method. The program classifies model calls and checks the totals for the full frame. No provider photograph or full reference grid is drawn in either figure.

To check these inputs independently, run [old_sites.py](old_sites.py) and [carrier_maps.py](carrier_maps.py) in the original fitting environment. Keep the resulting **private** `historic_display.npz` and `carrier_maps.npz` together outside the repository. Set `CP_ORIGINALS` to the directory containing `094.mat`, `20160329_094452_1_721.png` and `LiuHuan_SXX_3554.bmp` from the providers. Run `python -B study/plates/derive_examples.py /path/to/private/outputs` from the checkout. The script verifies all three original masks against [the file index](../records/catalog/CPENG9187-INDEX.csv) before and after conversion. It checks all the displayed results without copying provider images or full mask files to the public folder. This additional step is optional.

Figure 5 reads the native 4,000 by 3,000 pixel grids. Each overlay is a union of exact pixel rectangles. In Figure 6 the bound and point are read separately from [the earlier decision record](../audit_decisions/) and [complete scoring](../audit_results/). Neither the illustrated frames nor the zoom positions were used to tune the models.

## Data credits

* The CiF illustration is a crop of IBM Research data. Retain the [CDLA-Permissive-2.0 terms](https://cdla.dev/permissive-2-0/) with any distribution of that material.
* The two masonry photographs in Fig. 5 are by [Storey and Snowball (2026)](https://doi.org/10.5281/zenodo.18458458). The figure uses crops, arrows and colored error overlays.
* The tunnel photograph is from [Complex Tunnel Crack Dataset, Luo et al. (2025)](https://huggingface.co/datasets/shiweiluo99/tunnel-crack-segmentation-dataset). The illustration rescales one photograph and shows the queried and complete labels in color.
* The masonry and tunnel adaptations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain all source files under the corresponding provider terms. Use the citation and licensing information for the original datasets when reusing the figures.
