# Correcting and auditing a crack map with the same checks

An inspector may prefer one connected false line to many small marks of the same total area. We measure both the number of background pixels and the number of wholly false regions. The previous [shared-mask experiment](../common_mask/) improved pixel discrimination but missed its joint decision on the latter count. That result motivated this separately specified comparison.

## What changed

Give a source-tuned SAM 2.1 Hiera Small decoder all the signed points. On that common mask a 5,917-parameter network learns which other pixels each reply should influence. Connected components on the score map accumulate the excess above a candidate level. Each retained region uses half a score unit. A region with no entire original component inside it uses an extra half. The [corrected proof, including mergers](PROOF.md) shows why the count of these latter regions is the exact worst-case increase in wholly false reviews over all binary assignments on unchecked pixels. The two equal charges are a design decision. The bound is on possible increases. It cannot predict actual false counts without data.

On a first draw of points, remove a positive location and its label from both computation paths. Reevaluate the decision, including connectivity and the peer cutoff computed from the other images. Sum the weighted errors of those withheld positives. Comparing two such sums estimates the change in true positives. Subtract that estimated change from the known change in marked area to estimate the change in false pixels. The connected count is evaluated separately. See [the paired identity](../common_mask/paired_audit.py) and [the withdrawal implementation](withdraw28.py).

## Results and sequence

The original [plan](FOLLOWUP.md) identifies the two required controls and both photographic archives. The [frozen inputs](INDEX.md) and [prediction record](LOCK.md) link them to the files. All point replies are simulated from released references. The 3,930 photographs are weighted equally by archive, then by three fits and three draws. On the 256-square grid, only cells with some unchecked native area participate in connectivity. The two rates use pooled unchecked native pixels within each archive, fit and draw.

| Method | Recall at 1% FPR (%) | Operating recall (%) | Background FPR (%) | Wholly false regions/photo |
|---|---:|---:|---:|---:|
| D, tuned decoder | 85.47 | 74.21 | 0.3823 | 2.017 |
| S, same selection applied to D | 85.51 | 74.22 | 0.3821 | 1.252 |
| R, update and selection | 86.50 | 74.89 | 0.3674 | 0.878 |

All eight prespecified intervals favored R on the photographic mean. [Read the paired intervals and qualifications](REPORTING.md), including the uniform-charge control that produced fewer false components, what happens at a fixed cutoff or list length, the accuracy of the paired audit, the separate 150-image laser stress test and a reporting correction for undefined secondary precision.

A [post hoc operating-point comparison](THRESHOLDS.md) gives the decoder access to the dense labels, four recorded rules and a free allocation of the same false-pixel budget among lots. It includes a second calculation that verifies every optimized bound.

## CPU replay from the released numbers

Download [RegionReviewReplay.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/point-checks-v1.2.0/RegionReviewReplay.zip). Check [its SHA-256](RegionReviewReplay.sha256) and extract in a private directory. From RegionReviewReplay, using Python 3.12 and NumPy 2.x, run

```sh
python -B region_review/verify_review.py
```

The program verifies 141 files, traces the checks and withdrawals, and recomputes 11 numerical reports (166,339 numerical fields). It takes several minutes. Images, accelerated inference and model fitting are unnecessary. The [two additional diagnostic commands](REPORTING.md#checks-added-after-the-outcomes-were-known) use the same files. The archive's common_mask folder holds three shared numerical modules. Keep them beside the region_review folder.

## Full reconstruction from provider inputs

Use a Linux host with CUDA and g++ supporting C++17. Use the [original dependency versions](../point_checks/requirements.txt), libarchive-c 5.3 and a system libarchive with RAR support for the preceding study. The next commands use absolute paths in the following environment variables.

* REPO is a checkout at this release. RUN is a separate private working directory. Follow the [shared-mask preparation](../common_mask/#rebuild-from-provider-archives) through its first eight weight checks, including the setup of RUN/common_mask and RUN/data. The earlier four providers need not be downloaded for this reconstruction. In particular, keep frozen.sha256, the U-MiT checkpoint and the anchor link in RUN/common_mask.
* ANCHORS is the directory with the five real-only source anchor folders. RUN_REPLAY is the extracted RegionReviewReplay/region_review directory. Obtain the provider inputs under their respective terms. See [Crack-Seg](https://docs.ultralytics.com/datasets/segment/crack-seg/), [Liu](https://doi.org/10.5281/zenodo.17335521) and [Wang](https://doi.org/10.5281/zenodo.23489155). The script requests their public archives and checks the identifiers of retained and excluded observations. Use provider downloads directly if a location changes.

```bash
set -euo pipefail
export PYTHONPATH="$RUN/common_mask:$REPO/common_mask:$REPO"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$RUN/region_review"
cd "$RUN/region_review"
cp "$REPO/region_review/"{*.py,levels.cpp,bank28.sha256} .
ln -s ../common_mask common_mask
ln -s "$ANCHORS" A
g++ -O3 -std=c++17 -fPIC -shared levels.cpp -o levels.so
python -B check_rule.py
python -B paired_rule.py
python -B withdraw28.py test
python -B run28.py verify
python -B fetch28.py seg liu laser
python -B restore28.py "$RUN_REPLAY"
for stage in prior sites seal_sites answers seal_answers predict seal_predict
do
  python -B run28.py "$stage"
done
python -B windows28.py seg liu laser --data common_mask/../data --surveys surveys --paired predictions --draw --check
python -B policy28.py pre seg liu laser --draws 0 1 2 --threads 6
python -B run28.py seal_pre
python -B withdraw28.py prepare seg liu laser
python -B expanded.py seg liu laser
python -B withdraw28.py finish seg liu laser
python -B run28.py seal_estimates
python -B screen28.py seg liu laser
mkdir frequency
cp "$RUN_REPLAY/num28/frequency/"frequency_*.{pt,json} frequency/
python -B frequency_maps28.py
python -B frequency_maps28.py --seal
python -B frequency_policy28.py pre seg liu laser
python -B frequency_policy28.py seal
python -B policy28.py score seg liu laser --draws 0 1 2 --threads 6
python -B frequency_policy28.py score seg liu laser
python -B overlap28.py seg liu laser
python -B geometry28.py seg liu laser
python -B marginal28.py seg liu laser
```

The restore step reconstructs the RGB arrays from all selected and excluded identifiers, without needing earlier archives as inputs for duplicate screening. The original screening path is in final_sources.py and prior_inputs.py. The optional refit of the assignment control uses the [original source bank](../point_checks/REBUILD.md). Make wide and contexts point to those directories and run `python -B frequency28.py 0 1 2 --verify` instead of copying the frequency files. [FREQUENCY.md](FREQUENCY.md) describes the matched training budget.

Compare survey, prediction, threshold and tracking seals in order. A different environment can change file encodings or numerical scores. Use array values and check for decision differences before comparing rates. For each panel and draw, outcomes/PANEL/dDRAW.npz maps to num28/data/PANELDRAW.npz, thresholds to num28/cut, tracking/PANEL/result.npz to num28/audit/PANEL.npz, and margins/PANEL/dDRAW.npz to num28/margins/PANELDRAW.npz. The numeric files for geometry, overlap and frequency retain their names. The main replay also includes earlier development outcomes in dev. No public release contains a third-party photograph or reference mask from these two follow-ups.
