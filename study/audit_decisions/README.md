# Decisions before full scoring

This deposit follows the [restricted-label protocol](../audit_protocol), the [secondary cutoff rule](../audit_cutoff) and the [input receipt](../audit_inputs). Predictions and queried-count summaries in this record precede the evaluation against the complete masks. Neither collection can be declared successful at this stage. The earlier training experiments and their size criteria are unchanged.

* **full.csv** means all enrolled photographs, with restricted reference queries. It contains 180 decisions, six comparisons per fitted start and collection. The primary comparison is Paired minus Direct.
* **inspect.csv** contains 30 separate decisions using inspection blocks only. These choices will be applied to the remaining blocks without alteration. The full-inventory simulations use separate query accounts.
* A declaration of 1 favors the first method. A declaration of −1 favors the second. Zero means defer. Limits and gains are in percentage points. Areas are counts of valid native pixels. Touching one cell charges the entire cell. Exposure is counted separately for each comparison.
* **ledger.zip** contains the restricted JSON records, including each model and logit digest and the complete-score-level cutoffs for both methods. The cutoff calculation uses the same labels. The next complete level is recorded to test maximality. No spatial label file or provider image is included.
* **receipts.json** binds each restricted record and its cumulative count curves. The curve files are represented by hashes here. The complete count records support independent replay. The summaries concern existing labels exposed by software, with no independent custodian or measured human review time.

Run `python study/audit_decisions/verify_choices.py` from a clean repository to check the table, hashes and threshold identities without a GPU, photos or model weights. The SHA-256 of receipts.json (H) is `cff9a19e9aff3c7f449d4e880817318c23b7d6e7fa6ef140d2a58cae0093882e`. The precommitted program must reproduce every score hash before using a full-mask result for comparison.
