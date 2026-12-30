# Membership of the two fixed inventories

The [protocol and file list](../audit_protocol) were recorded before obtaining these collections. The [cutoff rule](../audit_cutoff) and the [window diagnostic](../audit_windows) are separate secondary questions. This directory is the enrollment record, prepared before rendering any predictions on either new inventory.

* CTCD supplied 292 image and mask pairs. All passed. The 141 images in the inspection folds are used only in an auxiliary block comparison, with the later blocks kept separate in that analysis.
* SZCrack supplied 1,466 pairs. Of these, 59 exceeded the 0.995 thumbnail cosine limit and 1,407 were retained. There are 46 filename blocks (23 inspection blocks with 713 images). The 114 CTCD blocks split evenly by block count. These are filename proxies, with no guarantee of site separation.
* Screening used 16,300 prior records, then the retained images in protocol order. The comparison includes the earlier excluded near-match. Eligibility uses decoded image content only. The files contain image and block identifiers, hash values and dimensions. No photograph, reference mask, cell label, full positive count or model result is included. Comparisons by image digest and thumbnail are not evidence of separation by structure.

## Reader amendment

The strict binary reader stopped during the CTCD format check. The 292 label BMPs have identical red, green and blue channels. Of these, 289 use only black and white. Three files, 775-2, 775-3 and 775-4, also contain intermediate gray levels across the 0–255 scale. For these files alone, classify values of 128 and above as foreground. This is a fixed half-range convention chosen by the study, as for the earlier gray-edge cases. Every other label still passes through the unmodified binary reader. All 1,466 SZ masks have one channel with codes 0 and 255. No study decision, sample stream, fitted model or site assignment was changed. The wrapper rejects any other unexpected encoding and checks the identities of the three files and the original reader.

## Reproduction

Obtain files and verify the prior image index as described in [the protocol instructions](../audit_protocol/README.md). Each SZ image and mask was verified against the pinned Git blob ID and byte size. Our acquisition used both the codeload stream and raw objects of that revision. The canonical ZIP suffices. The member contents determine the results. Use this reader wrapper in place of the strict build command.

```text
python survey_decode.py audit_inputs inputs decoded new_panels
python verify_enrollment.py audit_inputs audit_roster.csv
```

Check the published identifiers and all file digests. For a check of this repository without private images, run `python study/audit_inputs/verify_enrollment.py`. The author-maintained simulation separates the label requests from evaluation in software. Reference masks must be decoded to serve these requests.

The SHA-256 of `record.json` (R) is `b83db909ee811ba39b24038249bafaf979f3b7b474152471c9c5148eef884d14`.
