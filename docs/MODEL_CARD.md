# Model Card

> Legacy demonstration. These files document an earlier benchmark-informed procedure. See the [controlled study](../study/) for the fixed protocol and reanalysis.

## Model

CF-CrackSynth trains a crack segmenter with source real images and
counterfactual target-background pairs.

## Intended Use

- Cross-domain infrastructure crack segmentation research.
- Studying synthetic supervision, hard-negative mining, and counterfactual
  consistency for thin-structure segmentation.

## Not Intended For

- Safety-critical deployment without site-specific validation.
- Replacing engineering inspection or human review.
- Training on datasets whose licenses do not permit the intended use.

## Inputs and Outputs

- Input image: RGB crack or crack-like infrastructure image.
- Output: binary crack mask probability.

## Training Signals

- Source-domain real image-mask pairs.
- Target-domain unlabeled backgrounds.
- Counterfactual positive images, negative backgrounds, and crack masks.
- Optional topology controls and quality-gated synthetic samples.

## Known Limitations

- Strong gains are not uniform across every metric and source-target cell.
- Hard-background false-positive reduction can trade off against recall.
- Dataset annotation width and mask convention differences remain important.
