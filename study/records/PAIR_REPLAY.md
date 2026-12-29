# Replaying an accepted insertion with two input files

This companion covers 6,400 accepted training records in 100 historical banks. It contains binary eligibility decisions, input identifiers, original checksums and the renderer. It contains no input photographs, source labels, target labels or network weights. No network connection or graphics processor is needed to replay a sample. Use files you are authorized to use. Keep any outputs containing image pixels within the same permissions as your original files.

## Choose a record

Use Python 3.12 in the directory containing replay_pairs.py. The two commands below use only the Python standard library. They check the digest lists and show the available banks and the first accepted record in the default bank.

~~~text
python -B replay_pairs.py list
python -B replay_pairs.py inspect
~~~

The default record uses the CRACK500 crop 20160222_081908_1281_1081.jpg and the CrackTree260 source mask 6749.bmp. The input map reports relative paths from the research archive. The two files may be stored anywhere. Use the original files without conversion. For any other record, pass the bank name and its 1-based number, for example

~~~text
python -B replay_pairs.py inspect --bank M/rank/cfd_to_s2ds_crack --number 12
~~~

A refers to real-only screening and ranking weights. B denotes the archived real-plus-synthetic weights. M denotes the equal-update mixed weights. The 20 ordered transfers include each of the five datasets once as a source for each different target. Every family has 20 ranked banks. A and B also have a separate set of 20 hash-ordered banks each, labeled random. M refers to the screening family in this file regardless of the starting point of the model being updated. The 64 accepted examples in a bank are shared by multiple fits. A record is an accepted draw and can reuse a background or source mask.

## Finding the inputs

Start with the research groups that released these data. Their pages link the datasets and citations. Confirm permitted uses with the providers. Download availability and file encodings can change. The replay accepts only the recorded original bytes. A provider link is not a guarantee of byte equality with any particular mirror.

|Dataset and provider|What to obtain for a draw|
|---|---|
|[CrackTree260 and CrackLS315, Zou et al.](https://github.com/qinnzou/DeepCrack)|An original JPEG for the background, or its binary BMP annotation when this is the source. CrackLS315 labels are listed separately by the provider.|
|[CRACK500, Zhang et al. and Yang et al.](https://github.com/fyangneil/pavement-crack-detection)|The named crop or corresponding PNG annotation. The training archive here used a crop distribution obtained through a secondary mirror. An uncropped photograph cannot be substituted.|
|[CrackForest Dataset, Shi et al.](https://github.com/cuilimeng/CrackForest-dataset)|JPEG photograph or MATLAB ground-truth file. For a source label the decoder selects class 2.|
|[S2DS, Benz and Rodehorst](https://github.com/ben-z-original/s2ds)|PNG image or the corresponding semantic annotation. The source decoder keeps white crack pixels, including in mixed-defect files.|

The directory names shown in the metadata are descriptive. They do not require a particular local directory hierarchy. Only the target RGB and source mask are needed for a single draw. The separate full archive contains all split decisions and text references.

## Reconstruct one pair

Use a fresh environment with NumPy 2.3.2, SciPy 1.16.3, Pillow 11.3.0 and scikit-image 0.25.2. The small archive includes pair_requirements.txt. The full numerical archive also includes the two scripts under core/ used in this check. Set PHOTO and MASK to the local paths of the target image and source annotation. Choose an output directory that does not yet exist.

~~~text
python -B replay_pairs.py one --image PHOTO --mask MASK --out one_example
~~~

For another record, use the same --bank and --number on both the inspect and one commands. If the originals retain their filenames, another option is to specify a directory containing them. Matching requires both a filename and a digest.

~~~text
python -B replay_pairs.py one --raw RAW --bank M/rank/cfd_to_s2ds_crack --number 12 --out second_example
~~~

The script checks file bytes and decoded arrays, unpacks the eligibility decision and rebuilds the example with its original draw seed. It compares the SHA-256 value with the archived training fingerprint before saving anything. It also reads the saved arrays and all nine PNG files back and compares them with memory.

* native.png and inserted.png show the two views used by U and V6. native_light.png and inserted_light.png are the illumination variants included in the original fingerprint.
* core.png is the synthetic positive label. support.png includes the halo. placement.png is the binary eligibility mask V. edge.png records selected edge pixels. nuisance.png records illumination changes. White means membership. These are training masks. A teacher decision cannot establish that a location is crack-free.
* training_arrays.npz contains the four uint8 views and five Boolean masks in their original order. receipt.json links the reconstructed and recorded digests to the input record. A discrepancy stops the check. Check source releases, file conversions, decoding and dependency versions before drawing conclusions.

## Check a complete bank or all 100 banks

The raw directory may use any layout. It must contain the relevant unmodified files. These commands write a JSON receipt only. They do not save regenerated images. Use a new report filename for each run.

~~~text
python -B replay_pairs.py verify --raw RAW --bank A/rank/cracktree260_to_crack500 --report one_bank.json
python -B replay_pairs.py verify --raw RAW --report all_banks.json
~~~

Each fingerprint covers the concatenated C-order bytes of images, core, support, nuisance, placement and edge. The four images are in native, inserted, native with illumination change and inserted with illumination change order. A bank digest covers the 64 lowercase hexadecimal fingerprints in accepted order, each followed by a line feed. The compact eligibility file uses NumPy packbits along the last pixel axis. Its 5,386 entries are distinct binary decisions reused where identical.

## Scope and independent checks

This path replays the accepted draws conditional on the recorded eligibility decisions. It does not simulate failed draws, recompute teacher scores, retrain networks, check external test files or establish the validity of the annotations. In the full numerical archive, run the following command to compare the pair records directly with the training logs, split roles, original input checksums and bank digests.

~~~text
python -B build_pair_records.py
~~~

After the corresponding fitting steps in RESTORE.md, an optional command rebuilds the compact records from local training caches into a new folder. The raw training caches are not needed for ordinary replay.

~~~text
python -B build_pair_records.py --caches PROJECT --folder NEW_PAIR_RECORDS
~~~

For teacher inference, acceptance decisions and fitted states from the original inputs, follow RESTORE.md and the separate reproduce.py one command in the full numerical archive.
