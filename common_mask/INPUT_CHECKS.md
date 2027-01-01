# Checks prompted by the input audit

These sensitivity analyses were specified after reading the archive encoding, identifying repeated photographs and initiating prediction, before comparative scoring on any of the new collections. The prospectively specified comparisons, retained cases, lots and inferences remain unchanged.

## Repeated files

Seven candidate pairs repeated a retained RGB image exactly. The airport duplicate and two A12 pairs had identical binary masks. For three A12 pairs and one Brazilian pair, the foreground masks differed. The retained records in each pair follow the predeclared lexical order. The alternate mask occupies the same coordinate frame and the same lot.

| Survey | Retained stem | Second stem | Pixels disagreeing |
| --- | --- | --- | ---: |
| A12 | APVD_05 | APVD_26 | 3,063 |
| A12 | APVD_01 | APVD_27 | 2,808 |
| A12 | APVD_02 | APVD_30 | 8,175 |
| Brazil | 917232_RS_290_290RS294095_19613_RAW | 917233_RS_290_290RS294095_19615_RAW | 5,432 |

Repeat the analysis once with all conflicting masks replaced and once with the affected photographs omitted. For replacement, retain the selected coordinates, request the corresponding alternate replies and recompute both outputs on every changed record. Recompute the peer thresholds in each affected lot. Include all three draws and fits. The three-survey comparison and the separate Brazilian stress test retain their specified roles. Keep the two additional comparisons descriptive.

## Larger resampling blocks

Several archive names suggest that distinct crop prefixes can belong to the same survey location. The archive also contains an exact duplicate across two airport prefixes. Repeat the uncertainty analysis, keeping every operating lot intact, merging airport groups under Jamestown, Jasper, Rockwood or DSC. The last block pools all unidentified camera prefixes. For A12 combine views by pavement material, for Xu merge consecutive blocks in runs of four (128 consecutive identifiers before screening). Resample these larger blocks within each collection with the same seed and 5,000 repetitions. Keep the computed predictions, thresholds and survey means unchanged. These are tests of dependence on blocking, not ground-truth asset identifiers or an estimate of population coverage.
