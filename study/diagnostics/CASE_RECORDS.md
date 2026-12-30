# Case and score records

Extract both `25_Case_Records.zip` and `27_Controls.zip` into one empty parent directory. The archives share the directory `diagnostics/` with disjoint files. Part 27 supplies the code, provenance and an internal SHA-256 manifest covering both parts. See `diagnostics/README.md` there. The numerical archive `16_Study_Records.zip` is separate.

| Path under `rep/` | Contents |
|---|---|
| `data/external_pairs.csv` | Recipe, parent and byte identities for 640 accepted synthetic examples, split over ten 64-pair banks across two targets |
| `data/external_masks.npz` | Eligibility masks for reconstruction in recipe order, packed across the last axis |
| `data/external_pilot.json`, `data/external_replay.json` | Initial check and replay fingerprints |
| `data/screen*.npz` | Teacher eligibility and score records for the external screening audit |
| `data/*.json` | Case selection, coordinates, prediction checks, device comparison and workload examples |
| `tiles/*.npz` | Float32 model scores on native tiles from four CiF test photographs and three arms |
| `stream/` | Per-image counts at two thresholds and 16 by 16 review grids for 45 trained models on the first CiF panel |
| `dark/` | Occupied 16-bit intensity-score bins and background/foreground counts per image on seven test sets, with run records |

The original photographs, source masks, personal correspondence and manuscripts are excluded. For original CiF inputs use the [IBM Research dataset](https://huggingface.co/datasets/ibm-research/cif-dataset/tree/758cdc9295456971027ee44553c2db013a60993b/data) under [CDLA-Permissive-2.0](LICENSE-CDLA-2.0.txt). Use the recorded hashes to check exact versions of provider files. Rights in third-party inputs remain with their respective owners. See the [study guide](https://github.com/YuyangBaoo/CF-CrackSynth/tree/study-v1.0.0/study) for provenance and limitations.
