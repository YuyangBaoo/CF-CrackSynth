# External input record

The [locked release](https://github.com/YuyangBaoo/CF-CrackSynth/releases/tag/point-checks-lock-v1.0.0) was published on 2026-12-31 at 20:14:39 UTC. The local execution log records the start of archive retrieval at 20:14:47 UTC, completion at 20:17:50, site-list completion at 20:24:14, sparse answer-list completion at 20:24:22 and the start of the first prediction jobs at 20:24:33. Execution times are from the job clock. This snapshot was prepared while map generation was running, before calculation of field outcomes.

* [inventory.csv](inventory.csv) lists retained and excluded records without file paths. The image-member field hashes the relative ZIP member name. The RGB digest includes size. Repeated variants or missing polygon files were filtered by member name before RGB decoding. The resolution cohort is a separate diagnostic containing records withheld for uncertain alignment.
* [inputs.json](inputs.json) records SHA-256 identifiers for RGB arrays, detector outputs, native observation files and the corresponding reply files. It contains no photographic pixels or reply values. For example, the SHA-256 of the sorted, compact JSON dictionary of main site record digests, with one final newline, is `c9c36a49fa9b5f3f7d66e3ec4b67accad9d11e2cd8a03a3ee8605ea892c664d1`. See [receipt.py](../receipt.py) and [files.py](../files.py).
* [Additional diagnostics](../ADDITIONAL.md) identifies reader decisions and questions formulated after catalogue access. See the [original protocol](../PROTOCOL.md) for the primary estimands. Later results have their own records.

## Prediction record

The [prediction receipt](predictions.json) was created after completing the main, alternate, fixed-count and decoder predictions. We committed this file before computing full-reference outcomes. The design dates are distinguished in [the primary protocol](../PROTOCOL.md), [additional comparisons](../ADDITIONAL.md), [the fixed-count study](../FIXED.md) and [the trainable decoder experiment](../DECODER.md). Model specifications and predictions were frozen at different stages. This record identifies our execution of the study.

There are 305 entries. They cover 168 main jobs, 40 jobs for unmatched mask resolutions, 52 entries for added controls and teacher screens, 24 fixed-count jobs and 21 decoder jobs (18 survey and three additional resolution jobs). The blocks identify map arrays by digest and, where relevant, a record of the sparse-sample audit. The receipt contains the hashes of the block metadata. It contains neither score maps nor provider masks. The hashes identify one run, so independent numerical replay need not reproduce a binary file across libraries.

Recompute the six top-level digests from the committed JSON from the repository root, using the Python standard library.

```bash
python -B -m point_checks.map_record --check point_checks/seals/predictions.json
```

For an end-to-end rerun see [the reconstruction instructions](../REBUILD.md).
