# Reproducing model and evaluation stages

The table check in README.md is self-contained. The following procedure additionally requires the relevant datasets, a Linux environment and a CUDA device. Some stages make network requests. Run the parts you have materials for. An option named --commands prints the calls for a stage before it runs.

## Environment and directories

The recorded device was a GeForce RTX 3090 with 24 GB of memory. Install the CUDA 12.8 builds of PyTorch 2.8.0 and torchvision 0.23.0, then the research dependencies in requirements.txt. The recorded environment is in record/design_lock.json. Use a clean Python 3.12 environment without conflicting OpenCV distributions. The separate desktop review program lists its own dependencies. It is unnecessary for research scoring.

Run each example from this directory. Substitute local paths for RAW, PROJECT, WEIGHTS_A.zip, WEIGHTS_B.zip and UMIT.pth. PROJECT is a separate, writable directory, ideally on an SSD. Allow substantial disk space for checkpoint tensors, native-resolution tiles, stored predictions, archive files and optional per-image histograms. Use a separate project for each experiment series. Rerun stages recognize some existing results. Preserve the delivered archive as an unmodified reference. Do not pass the original training archive to a program that writes outputs into the same directory.

~~~text
python -B reproduce.py unit --project PROJECT
python -B reproduce.py check
~~~

The entry point sets PYTHONPATH to core/ and this directory. For direct calls to scripts outside reproduce.py, set the same search path. In a POSIX shell from the kit directory use the following settings.

~~~sh
export PYTHONPATH="$PWD/core:$PWD"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
~~~

## Data restoration and the two source families

Use the original, unmodified files in a directory tree below RAW. The resolver accepts different directory layouts. It matches leaf names without regard to case and requires the recorded byte digest. It then checks both the decoded RGB array and the binary mask. It checks duplicates and sample identities using the manifests. Do not transcode, rotate or rename files. A similarly named dataset on another mirror may contain different bytes.

|Input|File pairs in the reconstruction manifest|Use|
|---|---:|---|
|CrackTree260|260|JPEG originals and BMP labels|
|CRACK500|3,368|Distributed cropped JPEG and PNG files|
|CrackLS315|315|JPEG originals and BMP labels|
|CrackForest Dataset|118|JPEG originals and MATLAB reference files|
|S2DS|743|All split PNG files and semantic labels, including multisurface defects|
|TUT|1,408|Released images and PNG masks, including the inventory of unused test files|
|CSF-50K|64|Fixed synthetic replay subset, required for branch B|

The byte-level map is catalog/CPENG9187-INDEX.csv. Columns original, role and reason give the split history and disposition of each file. The list of excluded and relabeled S2DS records is recoverable from that index and the audit files. The data providers are cited in the manuscript. The larger synthetic overlap audit and the public segmentor check require the full training release or the validation and testing subsets, as indicated below.

The [pair replay guide](PAIR_REPLAY.md) links the four provider pages for the five historical datasets. Use [the TUT provider page](https://github.com/Karl1109/TUT) for the separate development set and [the CrackSegFlow project](https://github.com/BabakAsadi94/CrackSegFlow) for the CSF-50K training release. Please follow the providers’ terms and use their distribution links. Neither the pair archive nor the full replication archive includes CSF photographs or their labels.

For both source families prepare the data once with --csf. For a real-only reconstruction without the 64 synthetic files, omit --csf and skip B and all later stages requiring B.

~~~text
python -B reproduce.py data --raw RAW --csf --project PROJECT
python -B reproduce.py restore --branch A --checkpoint WEIGHTS_A.zip --project PROJECT
python -B reproduce.py restore --branch B --checkpoint WEIGHTS_B.zip --project PROJECT
python -B reproduce.py one --branch A --project PROJECT
python -B reproduce.py one --branch B --project PROJECT
~~~

WEIGHTS_A.zip is the accompanying real-only bundle with 15 tensor files and 15 metadata files. WEIGHTS_B.zip is the earlier real-plus-synthetic bundle with 15 archived tensors. Both full zip digests and all entry digests must agree with record/weights_A.json and record/weights_B.json. The one-step checks regenerate a single transfer, CrackTree260 to CRACK500, seed 0. They compare matched bank and fitted-model digests against the reference. Different numerical libraries or GPU families can change model bytes. Keep such runs separate and document discrepancies.

Instead of loading A, train new grouped source models in a fresh project after the data step. The development rerun is optional and uses the TUT files. The supplied selection is read from dev/. Recreating the earlier B training process or the CrackSegFlow generator is outside this package.

~~~text
python -B reproduce.py source --project PROJECT
python -B reproduce.py development --project PROJECT
~~~

## Replaying a pair or a bank without fitted models

The [pair replay guide](PAIR_REPLAY.md) gives two-file and batch examples. The portable record includes binary eligibility regions, including for hash order. The following two commands audit the input map against the study and display the identity and digests of the first accepted draw. They read no original image pixels. The report in record/pairs_verified.json documents a separate replay from the unmodified inputs and the compact distribution on a processor with no graphics device exposed.

~~~text
python -B build_pair_records.py
python -B replay_pairs.py inspect
~~~

## Historical stages

For a small run use --source 0 --target 1 on both the historical and score commands. The indices are CrackTree260, CRACK500, CrackLS315, CFD and S2DS in that order, starting at zero. Full matrix summaries require all off-diagonal cases.

~~~text
python -B reproduce.py historical --branch A --project PROJECT
python -B reproduce.py score --branch A --project PROJECT
python -B reproduce.py historical --branch B --project PROJECT
python -B reproduce.py score --branch B --project PROJECT
python -B reproduce.py strong-fit --project PROJECT
python -B reproduce.py strong-score --project PROJECT
python -B reproduce.py roles --project PROJECT
python -B reproduce.py exact-queues --project PROJECT
python -B reproduce.py link-pilot --project PROJECT
python -B reproduce.py link-full --project PROJECT
python -B reproduce.py edit-pilot --project PROJECT
python -B reproduce.py edit-full --project PROJECT
python -B reproduce.py factor-fit --project PROJECT
python -B reproduce.py factor-score --project PROJECT
python -B reproduce.py turnover --project PROJECT
python -B reproduce.py review-history --project PROJECT
python -B reproduce.py timer --project PROJECT
~~~

For link-pilot and link-full, all methods for a given starting state are fitted before the evaluator reads that record's outcomes. The six extra tensors are kept in memory only through scoring. The per-run record stores the state hashes, bank hash, losses, complete calibration curve, accuracy and structural scores. The matching implementation never creates a quadratic pixel-pair array. In exact-queues, all integer false-positive and true-positive counts at score groups are retained. The estimator keeps the endpoint with the largest common integer false count under each allowance.

The edit steps use the same historical records and the evaluation function in link_control.py. Execute them from the original A and B materials after the historical and score stages. The two seed-0 pilots reproduce the edge-weighted and unlinked controls and fit three counterfactual conditions. The full run checks each ordered bank and each matched calibration. The test allocates at most 5.8 GiB of PyTorch-managed device memory per process. Training includes deliberately mismatched labels for diagnosis. Do not use either mismatched condition as a trained detector. For this step no CiF or DeepCrack files are needed.

## Matched substitution of synthetic inputs

This additional historical sensitivity check needs the grouped A data, its anchor files, the A adaptations and A scores. Start with data prepared using --csf. Set CSF to the unmodified licensed CSF-50K directory containing training/images and training/masks. The optional input step adds only missing files from the fixed pool. Six file pairs in the pool also occur among the replay pairs. For those, decoded image and binary label equality are accepted if the portable preparation reencoded the same pixels.

~~~text
python -B reproduce.py mix-input --project PROJECT --raw CSF
python -B reproduce.py mix-pilot --project PROJECT
python -B reproduce.py mix-full --project PROJECT
~~~

The pilot first requires equality of the original source state and the full sequence of epoch losses for one seed. The training pass, optimizer, real-image order and batch schedule are preserved. In the replacement arm, every pair of passes reserves exactly one occurrence per real sample and fills the other slot from a stream of permutations of 4,000 synthetic examples. The two factors in AA, MA, AM and MM are the source initialization being adapted and the pair of frozen models screening and ranking adaptation images. A models used real data. M models used the replacement stream. The AA control is reused. Three additional combinations share the same grouped splits and the same real-only replay. analysis/mix contains separate signed comparisons for changing either factor and their interaction. No new external performance estimate or new selection results from this check.

## Initial external panel

The CiF provider is [IBM Research](https://huggingface.co/datasets/ibm-research/cif-dataset). The code verifies the pinned release and per-shard digests. The provider files include labels. The training loader projects RGB and metadata and stores the chosen crop separately. Run fitting with the RGB cache only. The workflow is designed to avoid labels during training. Separate data custody and independent timing certification require institutional procedures beyond these scripts.

~~~text
python -B reproduce.py external-input --project PROJECT
python -B reproduce.py external-fit --project PROJECT
python -B reproduce.py external-seal --project PROJECT
python -B reproduce.py external-input-test --project PROJECT
python -B reproduce.py external-score --project PROJECT
python -B reproduce.py external-tables --project PROJECT
python -B reproduce.py check-panel --project PROJECT
python -B reproduce.py diagnostics --branch A --project PROJECT
python -B reproduce.py diagnostics --branch B --project PROJECT
~~~

Use --retain-histograms on both external-score and check-panel for full draw-level arithmetic checks. Otherwise the default arithmetic check uses pooled histograms and operating counts. The distributed panelresults directory contains the portable statistics, summary records and resampled vectors. The large per-photograph bin histograms are omitted. The original verification report is record/panel_full_arithmetic.json.

### Joint teacher errors on the original CiF windows

This retrospective diagnostic uses exactly the 480 study C crops and the five locked teachers. It changes no models, selections or external decision rules. After external-score, from the archive root, choose two unused paths for the outputs.

~~~text
python -B screen_union.py replay PROJECT PROJECT/screen_votes.json --classes PROJECT/screen_classes.json --core core
python -B screen_union.py tables PROJECT NEW_UNION.csv
python -B screen_strata.py PROJECT NEW_STRATA.csv
~~~

The replay checks each teacher's original counts for every image. The two output records store frequencies of the 32 possible sets of teachers that marked a given pixel as eligible. The first separates reference-positive from other valid pixels. The second records reference class 2 including any overlap. The arithmetic-only reconstruction uses the provided counts and verifies the parent checksums. For each window of size n with y positives and v eligible locations, a uniform sample of exactly v locations would include y times v divided by n positives in expectation. This reference calculation uses no random masks or fitted choices. It does not model spatial shape.

## Released U-MiT and the synthetic shape audit

Obtain the U-MiT segmentor identified by the [CrackSegFlow authors](https://github.com/BabakAsadi94/CrackSegFlow). Its parameter-file SHA-256 is 8be0ec64b6aa405a01e2fca5611c7f7e125af081767d50ef30b7e1af7d990c79. UMIT.pth designates this file. Set CSF to the directory immediately above training, validation and testing. Each contains images and masks in PNG format. Keep these steps separate from adaptation.

~~~text
python -B reproduce.py reference-fit --raw CSF --checkpoint UMIT.pth --project PROJECT
python -B reproduce.py reference-score --raw CSF --checkpoint UMIT.pth --project PROJECT
python -B mask_overlap.py collect PROJECT/data PROJECT/overlap catalog CSF
python -B csf_rgb.py scan CSF PROJECT/overlap catalog
python -B csf_strata.py replay CSF UMIT.pth PROJECT/reference2 PROJECT/overlap catalog
python -B mask_overlap.py summary PROJECT/overlap PROJECT/analysis/overlap
python -B csf_rgb.py summary PROJECT/overlap PROJECT/analysis/overlap
python -B csf_strata.py summary PROJECT/overlap PROJECT/reference2 PROJECT/analysis/overlap
python -B csf_standard.py PROJECT/overlap PROJECT/analysis/overlap
~~~

The first step recovers the 5,000-case calibration. The second uses the selected threshold on the synthetic test split and the five historical targets. The later steps check exact file and shape recurrence and stratify the same predictions. The mask and RGB scans require the full release. No synthetic shape is regenerated in this diagnostic. The grouping by square symmetries and the size adjustment do not identify a causal training effect.

## Later DeepCrack replication

The loader pins the [Liu et al. archive](https://github.com/yhlleo/DeepCrack/tree/8202a60701068645c883ed68b95fd3f30914d90c/dataset) and requires byte-range access. The first command reads the directory and the training-image range. It binds the new training manifest to a newly dated copy of the fixed follow-up design after verifying the original input identities, split decisions and 288 training selections. The copy retains the initial CiF freeze as its provenance parent. Use the supplied A and B source weights for exact matching. This recreation cannot establish when a new user first saw any benchmark.

~~~text
python -B reproduce.py deep-train-input --project PROJECT
python -B reproduce.py deep-smoke --project PROJECT
python -B reproduce.py deep-fit --project PROJECT
python -B reproduce.py deep-seal --project PROJECT --checkpoint UMIT.pth
python -B reproduce.py deep-test-input --project PROJECT
python -B reproduce.py deep-score --project PROJECT --checkpoint UMIT.pth
python -B reproduce.py deep-tables --project PROJECT
python -B reproduce.py review-tables --project PROJECT
~~~

The full ZIP request is made by deep-test-input after a seal. The review-tables step also needs the historical review-history output. It rebuilds descriptive comparisons and whole-batch resamples. Study D is a separate experiment, without replacing the result for C.

## Separate field review study

The following procedure combines prior material from C and D. In particular, keep the initial test shards, the training RGB cache, both identity indices, the historical model store, the newly created CiF freeze, and the DeepCrack archive and manifests in PROJECT. The field plan checks the model registry before contacting the provider. The input command fetches the 56 remaining CiF test shards. It uses approximately 10.17 GB for those files alone.

~~~text
python -B reproduce.py field-seal --project PROJECT
python -B reproduce.py field-input --project PROJECT
python -B reproduce.py field-score --project PROJECT
python -B reproduce.py field-tables --project PROJECT
python -B identity_audit.py PROJECT PROJECT/analysis/identity
~~~

The field study uses the same real-source models and the fitted CiF readouts. There is no optimization step here. The evidence includes ordered cell scores, counts by cell, and the index of included records. The separate identity audit uses only identifiers, dimensions and digests. It compares the 380 training photographs actually used with all 1,858 test records. It does not audit unused provider training images.

## What changed during technical checks

The stored core inventory is fixed. The later analyses have separate scripts and records.

* The historical readout extension needed empty per-transfer output directories before writing resampling arrays. The entry point creates those directories. It uses the original extension code for scoring.
* The optional timing calculation had an extra singleton axis. The measured performance numbers come from the corrected timing script. No endpoint depended on this timer.
* The public segmentor diagnostic normalized the threshold scalar for recording before evaluation. The later aggregation of external operating points assigns the single target name explicitly.
* In the correspondence pilot, the in-memory calibration dictionary used numeric thresholds as keys. The stored JSON had string keys. The first comparison stopped. The corrected code round-trips the current record through JSON before testing exact equality. No rounding tolerance was introduced. The earlier code, initial plan, numerical test and the four independent key-only checks are retained under record/. Model fitting and the reference scores were unchanged.

* The first matched substitution pilot recovered the original source training history but looked for the first adaptation metadata file under the score directory. It stopped before scoring any new condition. The fit and score paths were disambiguated and the pilot was repeated from source training. The initial plan, code and source records are retained under record/.

The original road and teacher audits in this package are records of earlier work. Rebuilding their descriptive tables is supported. Repeating the original human judgments, establishing observer independence or recovering unrecorded model selection decisions is outside these scripts. No external test or annotator agreement claim rests on those audits.


## Optional shortcut for matched sources

The normal mix-pilot and mix-full sequence trains the replacement models from scratch. To reuse the accompanying 15 matched source states instead, first restore the exact A bundle (file 17) into a new project and complete the usual data and preparation steps including mix-input. Before mix-pilot, and only while PROJECT/mix does not yet exist, run the commands below using the separate archive supplied as file 21.

~~~text
python -B matched_restore.py WEIGHTS_M.zip
python -B reproduce.py mix-restore --checkpoint WEIGHTS_M.zip --project PROJECT
~~~

Both commands verify the archive member names and bytes against mix/source. The second installs only verified tensors and their original source records. The subsequent pilot reuses these training records and builds the adaptation controls. This shortcut does not verify source training afresh. Starting without the shortcut allows independent retraining.

## Transfer to the published segmentor

This optional retrospective test begins with the same released weights as reference-fit, never retrains the generator, and keeps A's teacher and ranker. It requires the A anchors, all completed real-only A fits, and both reference-fit and reference-score in this project. Use the default A branch. Keep the reference files separate from the new output under PROJECT/xfer.

~~~text
python -B reproduce.py public-pilot --project PROJECT --checkpoint UMIT.pth
python -B reproduce.py public-full --project PROJECT --checkpoint UMIT.pth
~~~

The first command checks the full seed-0 route from CrackTree260 to CRACK500, including a second V6 fit, then compares every primary operating point for the unmodified model with the reference record. The second scores one common published initialization, source replay only, H, E, U, V6 and ST. It uses the same 20 A banks. Each sampling schedule changes example order. The released network has a single initialization, so there are no independent starting seeds. Within this comparison we use the same real-source validation procedure for each threshold. This differs from applying the published segmentor with the CSF-validation threshold. The two uses have identical ranking endpoints.

The first attempt stopped during U before any records for the pilot case were evaluated. A 7 GiB process allocation cap was too low. We repeated the same plan with a 10.5 GiB cap. Only the device allocation limit changed. The program rechecked the existing source replay by fitting it again and requiring exact state and loss equality. The progress lines and file digests are in record/public_retry.json. The optional CPENG_MEMORY_GIB environment variable applies a per-process memory fraction. Leave it unset on a single idle 24 GB card. Keep all gradient, sample, batch, precision and optimization settings fixed.

## Checks of data preparation and list selection

portable_m_check.json records a second, isolated import of the fixed 4,000-pair pool. We used unaltered bytes from the research archive as the raw CSF directory, plus the 64 replay pairs already rebuilt. The script checked 8,000 original digests, including twelve files already present in the replay. Six of the twelve had different encodings and matched after decoding. Repeating import produced the same files. The final training arrays agree with mix/pairs.json. This validates data conversion on the archived release. It does not establish independent provenance of synthetic content.

The optional verify_mix_portable.py check requires the research team's multipart archive and a portable project built with the replay. From the kit root, on Linux run the command below. The regular mix-input procedure above does not require the private archive.

~~~text
PYTHONPATH=core python -B verify_mix_portable.py ARCHIVE_PARTS PORTABLE_PROJECT mix
~~~

For the separate desktop package, pass the directory containing review_lists.py and allocation.py. The test uses generated scores. It never opens a field image. The old label protected corresponds to joint in the application. Ten methods use the same two input rankings, including F and J, and match the ten corresponding choices in the field script. The field study with six scoring methods adds eight further choices. A separate illustration in the application package checks 550 rows of cell coordinates, scores and loss bounds on five synthetic images.

~~~text
python -B desktop_compare.py PATH_TO_19_Offline_Inspection
~~~


## Optional inspection of real example predictions

Only after both full A and B historical scoring passes, run the following command. The argument after PROJECT is a new path for a private file. No photographs are bundled with this program.

~~~text
python -B casebook.py PROJECT INTERNAL_CASES.html
~~~

The scoring script keeps the seed-0 predictions for one positive input per historical target and one negative if available, using the minimum hash within each stratum. The selection is fixed by the original ID and mask status only. The display reconstructs the six fixed input grids and 360 score arrays in two conditions. The source threshold is independent of target labels. The second condition retains the longest whole-score prefix up to 1% pixel FPR on the complete target test split. That threshold uses reference labels and is for retrospective diagnosis only. Unlike the interpolated operating point in the main paper, it cannot split a tie. The script checks mask counts against the scoring records, including the negative example. The resulting local page contains real photographs and annotations. Keep it private unless every required permission permits sharing.
