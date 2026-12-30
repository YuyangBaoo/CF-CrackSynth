# What the two registered contrasts show

The primary records here were saved before subsequent exploratory work. This summary also reports later diagnostic comparisons. For each of 15 fixed fits per arm and each of two independent-of-selection collections, the compressed archive contains the score record, per-photograph counts and paired bootstrap draws. It contains no photographs, polygons or label rasters. Source collections are [dacl10k](https://dacl.ai/) and [Storey and Snowball](https://doi.org/10.5281/zenodo.18458458). The primary article and data providers retain their respective rights. Consult each provider to obtain the images and ground truth.

The first [public record](../registration/PROTOCOL.md) fixed the primary rule and networks. The [second record](../evaluation/README.md) fixed the inputs and controls. The second GitHub release was published on 30 December 2026 at 10:14:08 UTC. We retrieved the protocol and metadata from their public URLs and checked the bytes at 10:14:42 UTC. The first field job began after that check. The primary computation finished at about 10:18 UTC, followed by a second computation from the per-image records. These times describe our workflow. A GitHub timestamp does not establish access by others or independent replication.

## Locked decisions

The two co-primary contrasts are percentage-point changes in recall at a matched 1% false-positive fraction among native background pixels. Each row gives the average of the three networks per source, then of the five sources, then of the two collections. Every photograph was retained. The intervals are conditional on the fitted networks and available collections, with 10,000 usable paired photograph draws. The unit is the photograph, with no guarantee of independent structures or locations.

| Paired minus | Bridge | Masonry | Average | 97.5% interval |
|---|---:|---:|---:|---:|
| Direct | +0.565 | +1.457 | +1.011 | +0.636 to +1.450 |
| Reassigned | +0.559 | +1.360 | +0.960 | +0.599 to +1.386 |

Both lower limits exceed zero. The separate convention requiring both point gains to exceed one percentage point was **not met**. Only 14 of the 30 start-by-collection comparisons favored Paired for each contrast. Removing CRACK500 as a training source reduced the two average gains to +0.206 and +0.146 points. Site-level uncertainty is unknown.

## Scope

The two contrasts alone cannot establish that comparing aligned outputs is needed. A prespecified confidence control that never compares the two predictions had higher mean recall than Paired in each collection. The difference for Paired minus confidence averaged −0.581 points with a descriptive 95% interval from −0.799 to −0.385. Paired exceeded Screened Direct by 0.067 points on average, with a descriptive interval from −0.118 to +0.250. At the fixed source cutoffs, Paired flagged some pixels on 719 of 721 bridge photographs without individual crack labels, averaged over networks. A simulated 10% review of bridge photographs returned only 1.47 hits in 97 inspections for each of the three primary arms. The original public U-MiT checkpoint also outperformed its adapted version. The training comparison and the suitability of this detector for field work are different questions.

## Check the primary calculation

Run the following command in the repository with Python 3 and NumPy. It verifies the archive and every numerical record against the original public inputs and fitted-model inventory. The registered program recomputes the matched contrasts from saved counts and bootstrap results and compares them with the published record. This calculation does not regenerate model predictions. Full reconstruction requires the reference data and model parameters. All plotted and tabled differences are rounded for presentation. The JSON files keep unrounded estimates.

```sh
python -B study/primary/replay.py
```

The companion checks use an independent sort of raw logits and reassess the cutoff after omitting each photograph. Their inputs and outputs are separate from the decision rule. See [the rationale and definitions](../evaluation/SENSITIVITY.md).
