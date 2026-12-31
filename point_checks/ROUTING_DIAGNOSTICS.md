# Reading the shared-mask prediction receipt

The [protocol](ROUTING.md) specifies the contrasts and their order. The [input ledger](ROUTING_INPUTS.md) describes the three collections. In [routing_predictions.json](seals/routing_predictions.json), each key under `maps_and_estimates` identifies a block manifest by SHA-256. Each manifest contains the input receipt, dimensions and digests of the seven integer logit fields for each of three fits, and the point-based estimates for the six restricted models. The fields have 256 × 256 cells. The original detector is fixed by the input receipt.

There are 85 blocks, including the short final block in each collection, and 56,007 predicted fields for 2,667 photographs. All fields are decoded and their checksums verified before producing this receipt. The trained parameters, check ledger and prediction manifests are separate records. None of these digests requires releasing the underlying photographs.

Two additional descriptive checks use the same predictions. These checks were specified after the original contrasts and before dense scoring.

1. Fix the background false-positive rate separately at 1% in each image, using the same tie rule as the survey analysis. Pool hits and divide by the total eligible crack pixels within each survey. This measures ranking within photographs even if their score scales differ.
2. Compute centerline Dice and boundary F1 at zero logit, preserving native resolution. Remove checked pixels after shape extraction. [The shape scorer](route_shape.py) checks the component calculation against a full-raster calculation.

Neither diagnostic changes the declared primary follow-up comparison. [The offline report](route_report.py) reads numerical counts and keeps the three fits together in each lot resample.
