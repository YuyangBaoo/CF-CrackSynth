
# Frozen 0714 experiment protocol

The controlled study uses a U-Net with a ResNet-18 encoder and no ImageNet
initialization. Source and synthetic baselines use AdamW for 120 epochs,
initial learning rate 1e-3, batch size 16, BCE plus Tversky loss, positive
weight 1.15, Tversky alpha/beta 0.27/0.73, horizontal/vertical flips, and
brightness/contrast augmentation.

CF-CrackGuard starts from the source-and-seed CSF-50K checkpoint and performs
one additional guard epoch. Pair construction is performed at 512 pixels.
CRACK500 and CFD targets are evaluated at 512 pixels; other benchmark targets
are evaluated at 256 pixels. Only source validation selects the probability
threshold. Target-test labels are reserved for final reporting.

Pair placement is restricted to teacher-valid surface pixels and is disjoint
from the native-ignore mask. The negative loss acts only on valid-background
pixels, outside-support consistency is evaluated only outside the intervention,
and the injected-mask response uses a fixed margin of 0.20. See
`S1_target_specific_configuration_0714.csv` and
`../results/pair_validity/route_qc_30.csv` for the route-level settings.
