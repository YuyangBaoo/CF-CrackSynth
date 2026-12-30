# Two additional descriptive analyses

These studies use existing checkpoints. They were designed after the paired experiment, after publication of the [single-view study](../one_view), and after acquisition of the concrete archive. No photograph or mask from either follow-up collection had been decoded in this project. No prediction had been made on either collection. This directory records the chronology and implementations separately so that subsequent results cannot affect the two primary questions or the methods.

## Which negatives matter?

Read [LABEL_TEST.md](LABEL_TEST.md). The supervised interventions alter the training targets using existing TUT annotations. They are separate from the proposed methods and from the earlier confirmatory scoring. The diagnostic contrast was motivated by the five previously studied domains. Those results are here in historical_effects.csv (R1 differences in fractions) and training_counts.csv. The result for a new collection could have the opposite sign. The 120 training records, tensor identifiers and Direct control records are indexed in label_states.json (SHA-256 `06aba75fcfec778127c8502400931066fdfa37eb2b7d34841987b34e38a7cab9`).

## A flagging allowance set without evaluation labels

Read [AREA_CHECK.md](AREA_CHECK.md). This question followed the primary tests on the bridge and masonry panels. The exact whole-level routine was checked on random arrays, then applied to existing results on these two panels. It uses the fixed single-view and paired models on the later concrete panel. The inspection value of an actual response is outside the experiment.

## Execution

The same image inventories, grids, 1% operating point and fixed training products apply. No role is assigned to these diagnostics in deciding primary success. Files are stored byte-for-byte. Run `python -B study/follow_checks/check_diagnostics.py` with Python 3.11+ for a standalone identity check. The training and scoring scripts use the integrated workspace in the computational release, with paths relative to the experiment root.
