# Rebuild the six figures

Run in a complete checkout, from the repository root. This step draws the figures from saved counts, score grids and query locations. No training, GPU, network access or automatic downloads are required for rendering. The Git tree contains neither provider photographs nor copies of their full reference masks.

Use Python 3.11 or later with NumPy, SciPy, Pillow, ReportLab and PyMuPDF (importable as `pymupdf`). Keep assertions enabled. By default the renderer uses Times New Roman and Arial from `C:/Windows/Fonts`. For another installation set `CP_FONTS` to the folder with the eight files named in [graphic.py](graphic.py), or `CP_LIBERATION` to a folder with the regular, bold, italic and bold italic Liberation Serif and Sans TTFs. Font substitution can affect line lengths. Font files are not distributed here.

```sh
# Checks the drawing inputs. Figure 4 requires no provider files.
python -B study/plates/build.py 4

# Set the paths below for all six figures or run a subset by number.
export CP_DIAGNOSTICS=/path/to/diagnostics
export CP_ORIGINALS=/path/to/original-masks
export CP_MASONRY=/path/to/masonry-archives
export CP_CTCD=/path/to/CTCD
export CP_OUT=/path/to/empty-output
python -B study/plates/build.py
```

In PowerShell use `$env:CP_OUT = 'C:/path/to/empty-output'` and the equivalent assignments for the inputs. The default output is `current-figures` in the current directory. Each PDF is 504 points wide. The scripts check the placed resolution of image objects, embed font subsets and write numerical checks for selected examples. PDF metadata may differ across builds.

| Figure | Question and selection | Required input |
| --- | --- | --- |
| 1 | How often does a teacher treat a labeled crack as background? The example uses the CrackTree260 network on crop 330 of the CiF check. The chart uses all five teachers. | `CP_DIAGNOSTICS/cases/audit_crop.npz` from the earlier [diagnostic replay](../diagnostics/README.md). With the specified record archive and authorized test shards, run `python -B rep/teacher_case.py "$CP_RECORDS" "$TEST" cases` in the extracted diagnostics directory. |
| 2 | Which pixels can two pasted masks identify? The diagram uses CFD 094 and the pre-update CrackLS315 network. Its reference is shown for explanation only. | `CP_ORIGINALS/094.mat` |
| 3 | What changes at 1% false-positive rate? Two previously illustrated transfers, seed 1. Each 64 by 64 crop maximizes the number of reference crack pixels whose decisions change. The counts are local and do not estimate typical gains. | `CP_ORIGINALS/20160329_094452_1_721.png` and `CP_ORIGINALS/LiuHuan_SXX_3554.bmp` |
| 4 | How does the difference vary by training collection and run? Minima and maxima in the first two panels have a different meaning from the resampling intervals in the third. | [Field results](../primary/) and [group checks](../evidence/groups/), both in the checkout |
| 5 | What do a gain and a loss look like? The two masonry frames use the median gain and median loss within the specified comparison. The crops emphasize changed crack decisions. | Set `CP_MASONRY` to the directory containing unmodified `masonry_crack_images.zip` and `masonry_crack_masks.zip`. |
| 6 | Is the direction of a change identifiable before complete scoring? The frame is the median by query count for comparison 3_2. The curves describe all 292 frames. | `CP_CTCD/train/1619-8.bmp` and `CP_CTCD/trainannot/1619-8.bmp`. The original archive layout and digest-named files also work. |

The three original masks are matched to [the file index](../records/catalog/CPENG9187-INDEX.csv) both before and after conversion. [old_sites.py](old_sites.py) and [carrier_maps.py](carrier_maps.py) document the extraction of historical grid scores in the training workspace. They are provenance scripts and are not executed by the drawing command. Figure 5 reads the native 4,000 by 3,000 pixel grids. Each overlay is a union of exact pixel rectangles. In Figure 6 the bound and point are read separately from [the earlier decision record](../audit_decisions/) and [complete scoring](../audit_results/). Neither the illustrated frames nor the zoom positions were used to tune the models.

## Data credits

* The CiF illustration is a crop of IBM Research data. Retain the [CDLA-Permissive-2.0 terms](https://cdla.dev/permissive-2-0/) with any distribution of that material.
* The two masonry photographs are by [Storey and Snowball (2026)](https://doi.org/10.5281/zenodo.18458458). The figure uses crops, arrows and colored error overlays.
* The tunnel photograph is from [Complex Tunnel Crack Dataset, Luo et al. (2025)](https://huggingface.co/datasets/shiweiluo99/tunnel-crack-segmentation-dataset). The illustration rescales one photograph and shows the queried and complete labels in color.
* The masonry and tunnel adaptations use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Obtain all source files under the corresponding provider terms. Use the citation and licensing information for the original datasets when reusing the figures.
