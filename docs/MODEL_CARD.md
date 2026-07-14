# CF-CrackGuard model card

## Model scope

CF-CrackGuard adapts a crack segmenter using labeled source cracks and
unlabeled target-domain backgrounds. The 0714 study focuses on suppressing
hard-background false positives while retaining useful crack sensitivity.

No trained checkpoint is distributed in the current repository. This card
describes the evaluated method and its evidence boundaries rather than a
downloadable production model.

## Intended use

- cross-domain infrastructure crack-segmentation research;
- evaluation of hard-negative mining and false-positive control; and
- reconstruction or audit of the released numeric experiments.

## Not intended for

- safety-critical deployment without site-specific validation;
- replacement of engineering inspection or human review;
- redistribution of third-party datasets or derived image panels; or
- commercial use where an upstream dataset license prohibits it.

## Training signals

The study combines source image-mask supervision, injected-crack supervision,
valid-background suppression, and outside-intervention consistency. The
unmodified control view may contain native cracks or uncertain regions; such
pixels are excluded from negative supervision by the ignore mask.

## Evidence interpretation

Across 20 off-diagonal cells, CF-CrackGuard achieves macro Dice 0.4297 and a
hard-background FP rate of 0.00719. Self-training has higher macro Dice
(0.4352), while CF-CrackGuard has a 41.3% lower hard-background FP rate.
Relative to CSF-50K, CF-CrackGuard changes Dice by +0.0039 and reduces the
hard-background FP rate by 56.0%.

These data support a false-positive-control interpretation, not a claim that
CF-CrackGuard is uniformly best on every metric, route, or operating point.
The E3 mechanism experiment also indicates that the independent contribution
of pairing/consistency is modest relative to the broader hard-negative system.

## Known limitations

- gains vary across source-target routes and metrics;
- false-positive suppression may trade off against recall;
- annotation width and mask conventions differ between datasets;
- the V6 RDD manual audit is not yet complete; and
- checkpoint-free evidence supports numeric audit, not immediate deployment.
