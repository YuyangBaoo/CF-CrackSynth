# From provider data to the paired comparisons

The [study design](PROTOCOL.md) fixes the main questions and endpoints. [Additional tests](ADDITIONAL.md), the [exact budget](FIXED.md) and the [trainable prompt controls](DECODER.md) are separate analyses. All commands run from the repository root on a Unix-like system. Use an empty experiment directory outside the checkout. A full rebuild requires much more space than numerical replay. Allow approximately 120 GB for models, data, priors, compressed scratch maps and output, with extra working space for refitting.

## Obtain the inputs

Use Python 3.12 and the [library versions](requirements.txt). Install [SAM 2](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4) at the indicated revision, including its configuration files. For inference provide the [official Hiera Small 2.1 checkpoint](https://github.com/facebookresearch/sam2#download-checkpoints) and the U-MiT checkpoint from [CrackSegFlow](https://github.com/BabakAsadi94/CrackSegFlow). Both hashes are checked in [detectors.py](detectors.py).

1. Put FittedPointModels.zip from the [initial lock](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-lock-v1.0.0) and AdditionalStates.zip from the [study release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-v1.0.0) under WORK. The trained SAM comparisons contain modified mask-decoder parameters. The ZIP includes the Apache 2.0 license, attribution and changes. No provider archive or original pretrained checkpoint is in these two files.
2. Obtain [17_Real_Source_Weights.zip](https://github.com/YuyangBaoo/CF-CrackSynth/releases/download/study-v1.0.0/17_Real_Source_Weights.zip) from the earlier study. Check its digest against [the archive list](../study/archives.csv). Set ANCHORS to the extracted directory that contains cracktree260, crack500, crackls315, cfd and s2ds_crack. If using the original study's restore command, select branch A. Each source directory must contain 0/anchor.pt, 1/anchor.pt and 2/anchor.pt. [anchors.csv](anchors.csv) identifies the loaded state tensors independently of the file serialization.
3. Review the terms of each [provider](inputs.csv). Download the listed files to WORK/datasets/PANEL/FILE, or use the fetch program. Keep source photographs and replies private.

```bash
export WORK=/path/to/experiment
export ANCHORS=/path/to/extracted/A
export UMIT=/path/to/U-MiT_best_val.pth
export SAM=/path/to/sam2.1_hiera_small.pt
export MAPS=/path/to/private/scratch/maps
PC="$PWD/point_checks"
(
  cd "$WORK" || exit 1
  sha256sum -c "$PC/archive.sha256" && sha256sum -c "$PC/additional.sha256" || exit 1
  python -m zipfile -e FittedPointModels.zip .
  python -m zipfile -e AdditionalStates.zip .
  sha256sum -c "$PC/weights.sha256" && sha256sum -c "$PC/AdditionalStates.sha256"
)
python -B -m point_checks.fetch "$WORK/datasets"
```

## Separated stages

The following is the serial version of the calculation. It uses the same tasks, seeds and partitions as the distributed run. No new training is part of this workflow. The map stage requires CUDA. Use the same working directories throughout.

```bash
set -e
bash point_checks/rebuild.sh prepare
bash point_checks/rebuild.sh predict
bash point_checks/rebuild.sh seal
bash point_checks/rebuild.sh score
bash point_checks/rebuild.sh report
```

- **Prepare** checks the nine archives, rebuilds the image roster and groups, predicts image-only maps, fixes point lists, then serves sparse labels. Compare WORK/inputs/inventory.csv and WORK/inputs/inputs.json with [the survey records](seals/). The roster workflow applies recorded exclusions by image identity and verifies every retained roster. To re-run the earlier-image search independently see the commands below.
- **Predict** accepts the survey records and sparse replies. It writes score maps and calculated estimates in blocks. The paired comparisons share both positions and labels. The alternate detector and acquisition tests use their specified locations. Input labels from other draws cannot enter a map.
- **Seal** checks completeness of all six record sets. [map_record.py](map_record.py) builds a receipt containing only identifiers, counts and digests. Compare WORK/predictions/predictions.json with [the prediction record](seals/predictions.json). A change in libraries or floating-point arithmetic can affect individual bins or the draws derived from the detector. Identify the first differing stage before interpreting a numerical discrepancy.
- **Score** requires all six seals. It rechecks requested labels against the references, reconciles native areas, verifies map content and scores unchecked sites. Multiple inspected pixels in a cell each remove exactly one pixel. It also extracts native skeleton and boundary measures, the fixed-count and within-image results.
- **Report** replays the numerical comparisons and bootstrap, estimates lot errors and generates reports under WORK/statistics/reports. This step also works with the numerical archive on CPU. Keep all numerical files together. To reconstruct the selected photographs privately, add `--maps "$MAPS" --private "$WORK/examples"` to `python -B -m point_checks.examples "$WORK/statistics"` while the working maps are still available.

## Fitting the additional controls

For the source bank follow [the source reconstruction](README.md#rebuilding-from-source-photographs). Keep refitted states in separate directories. The following fits each of the two constant-mass variants and each route through the SAM decoder three times.

```bash
B="$WORK/bank"
O="$WORK/new-fits"
python -B -m point_checks.normalization "$B/points" "$WORK/fitted" "$O/contrast"
python -B -m point_checks.sam_features "$B/source" "$SAM" "$B/sam_features"
for s in 0 1 2
do
  python -B -m point_checks.sam_train "$B/source" "$B/points" "$B/sam_features" "$SAM" "$O/sam_tuned" --seed "$s"
  python -B -m point_checks.sam_train "$B/source" "$B/points" "$B/sam_features" "$SAM" "$O/sam_image" --seed "$s" --image-only
done
```

## Earlier development material

The [earlier study](../study/CURRENT.md) identifies its development surveys and data readers. PREVIOUS contains past.npz and the eight prepared survey directories enumerated in [history.py](history.py). For an independent historical search and the simulation check use new output directories. The primary survey itself does not require access to these photographs.

```bash
python -B -m point_checks.history "$PREVIOUS" "$WORK/search.npz"
python -B -m point_checks.inventory "$WORK/datasets" "$WORK/search.npz" "$WORK/screened"
python -B -m point_checks.registration "$WORK/datasets" "$WORK/search.npz" "$WORK/screened" "$WORK/other-resolution"
python -B -m point_checks.simulation "$WORK/dev-bank" "$WORK/draws" --rebuild "$PREVIOUS" --checkpoint "$UMIT"
python -B -m point_checks.simulation "$WORK/dev-bank" "$WORK/draws" --fitted "$WORK/fitted"
python -B -m point_checks.simulation "$WORK/dev-bank" "$WORK/draws" --reduce "$WORK/statistics/simulation"
python -B -m point_checks.simulation_stats "$WORK/statistics/simulation"
```

The first eight photographs of each hashed ordering contribute to each development lot. There are 512 replicates per lot. The alternative split fractions use the same first 128 replicates. This experiment evaluates repeated sampling from fixed images. The separate uncertainty calculation in the survey resamples lots.
