# Rebuild the six figures

Run in a complete checkout, from the repository root. This step draws the figures from saved counts, score grids and query locations. No training, GPU, network access or automatic downloads are required for rendering. The Git tree contains neither provider photographs nor copies of their full reference masks.

Use Python 3.11 or later with NumPy, SciPy, Pillow, ReportLab and PyMuPDF (importable as `pymupdf`). Keep assertions enabled. By default the renderer uses Times New Roman and Arial from `C:/Windows/Fonts`. For another installation set `CP_FONTS` to the folder with the eight files named in [graphic.py](graphic.py), or `CP_LIBERATION` to a folder with the regular, bold, italic and bold italic Liberation Serif and Sans TTFs. Font substitution can affect line lengths. Font files are not distributed here.

```sh
# Figures 3 and 4 require no provider files.
python -B study/plates/build.py 3 4

# Inspect the earlier version of Fig. 2 without provider photographs.
python -B study/plates/build.py --score-diagnostic 2

# The current Fig. 2 uses the same two provider files as Fig. 5.
export CP_MASONRY=/path/to/masonry-archives
python -B study/plates/build.py 2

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
| 2 | How does a training pair constrain labels, and how does the choice of cutoff affect inspection? [Diagram and checks](workflow.py) | [Insertion and response grids](data/carrier_maps.npz), [field score maps](data/cases/0_0_union.npz) and the two masonry ZIP files used for Fig. 5. |
| 3 | Where do the two models disagree at a 1% survey false-positive rate? The white points are detections by either model. For each previously illustrated transfer, the two close-ups classify detections at the same locations in the outlined square. | [Historical scores and cutoffs](data/historical.npz) and [local classifications](data/local_calls.json) |
| 4 | How much does the difference change with the training source, resampling unit and control? Panels a and b show run ranges. Panel c shows intervals. Each mark in panel d compares all three procedures on a common training start. | [Matched contrasts](../control_checks/results/matched.csv), [resampled photographs](../control_checks/results/photographs.json) and [analysis code](../control_checks/), all in the checkout. |
| 5 | What do a gain and a loss look like? The two masonry frames use the median gain and median loss within the specified comparison. The crops emphasize changed crack decisions. | Set `CP_MASONRY` to the directory containing unmodified `masonry_crack_images.zip` and `masonry_crack_masks.zip`. |
| 6 | Is the direction of a change identifiable before complete scoring? The frame is the median by query count for comparison 3_2. The curves describe all 292 frames. | `CP_CTCD/train/1619-8.bmp` and `CP_CTCD/trainannot/1619-8.bmp`. The original archive layout and digest-named files also work. |

## Checking the examples

Figure 2a shows the two edits, their shared ResNet-18 U-Net and the permitted labels. The supervised source stream uses the same trainable network. The diagram shows its contribution in the total loss. One pass is sufficient to score a new image.

Figure 2b shows the largest core intersection among the twelve pairs for CFD 094 (CrackLS315, seed 0, pair index 371). The displayed region covers rows 36–235 and columns 28–227, zero based. The first grid overlays the two generated cores on the original model score. The remaining grids show the scores on both edits before updating. The arrows point to column 135, row 122, on a pre-existing crack outside both cores and their rendered fringes. This location was chosen to illustrate discordant predictions. On this single pair the insertion loss pushes the two logits in opposite directions. Direction arrows have arbitrary length. They are determined before any parameter update. [Recalculate all six directions](../control_checks/pixel_example.py) from the two public score grids and masks. Across the full grid, 62,901 pixels lie outside both cores, 1,786 under A only, 664 under B only and 185 under both. Of 606 existing crack pixels, 578 were outside the cores. Both views scored above 0.5 on 156 of these and on 17 background pixels. This diagnostic is separate from the operating cutoffs.

Figures 2c and 2d return to the photograph in Fig. 5a. The field model used CrackTree260 and the common pool of training images, seed 0. After a single forward pass, each native pixel receives its grid score by pixel center. At the source cutoff of 0.15, image 041 has 29,355 true and 245,101 false detections in native pixels. At 1% false-positive rate over the full masonry survey it has 10,027 true and 60,684 false detections. No score on this photograph ties the survey cutoff. The code checks both sets of counts against the archived rows. The figure source requires the two unmodified [Storey and Snowball archives](https://doi.org/10.5281/zenodo.18458458) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It writes an embedded-font PDF, editable SVG, previews and numerical checks into the output directory.

For Fig. 3 we used the original examples from CRACK500 and CrackTree260. Direct and Paired used the common TUT carriers, seed 1 and survey-specific ranking cutoffs. No scores tie the boundary on either frame. We report the first 64 by 64 square in row-major order maximizing the number of labeled crack pixels where predictions differ. Counts in these selected details do not estimate average performance. For each box the numerical record contains local indices only for true positives of at least one method. The program classifies model calls and checks the totals for the full frame. Figures 2b and 3 use derived score and decision grids. The provider photograph in Fig. 2c comes from the masonry archives.

To check these inputs independently, run [old_sites.py](old_sites.py) and [carrier_maps.py](carrier_maps.py) in the original fitting environment. Keep the resulting **private** `historic_display.npz` and `carrier_maps.npz` together outside the repository. Set `CP_ORIGINALS` to the directory containing `094.mat`, `20160329_094452_1_721.png` and `LiuHuan_SXX_3554.bmp` from the providers. Run `python -B study/plates/derive_examples.py /path/to/private/outputs` from the checkout. The script verifies all three original masks against [the file index](../records/catalog/CPENG9187-INDEX.csv) before and after conversion. It checks all the displayed results without copying provider images or full mask files to the public folder. This additional step is optional.

Figure 4d compares Direct and Confidence with Paired for each shared training start. In each source block the three marks from left to right refer to seeds 0, 1 and 2. The fourth panel is descriptive. The primary comparisons remain Paired against Direct and Shuffled. The same fitted states recur across surveys.

Figure 5 reads the native 4,000 by 3,000 pixel grids. Each overlay is a union of exact pixel rectangles. In Figure 6 the bound and point are read separately from [the earlier decision record](../audit_decisions/) and [complete scoring](../audit_results/). Neither the illustrated frames nor the zoom positions were used to tune the models.

## Data credits

* The CiF illustration is a crop of IBM Research data. Retain the [CDLA-Permissive-2.0 terms](https://cdla.dev/permissive-2-0/) with any distribution of that material.
* The masonry photographs in Figs. 2 and 5 are by [Storey and Snowball (2026)](https://doi.org/10.5281/zenodo.18458458). Figure 2 shows a scaled photograph with separate decision maps. Figure 5 uses crops, arrows and colored error overlays.
* The tunnel photograph is from [Complex Tunnel Crack Dataset, Luo et al. (2025)](https://huggingface.co/datasets/shiweiluo99/tunnel-crack-segmentation-dataset). The illustration rescales one photograph and shows the queried and complete labels in color.
* The masonry and tunnel adaptations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain all source files under the corresponding provider terms. Use the citation and licensing information for the original datasets when reusing the figures.
