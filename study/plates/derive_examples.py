"""Prepare numerical inputs for Figs. 2 and 3 from authorized local records.

Run after old_sites.py and carrier_maps.py. The private archives contain
provider data. Keep them outside the repository. Only analytical outputs
from the arrays named explicitly below are needed to draw the figures.
"""

from pathlib import Path
import argparse
import json
import numpy as np
from graphic import archived_mask

CASES = {"01": "crack500/test/000800", "40": "cracktree260/test/000021"}


def match(case, scores, reference):
    """Return the chosen square and outcomes only at local positive calls."""
    hit = []
    totals = {}
    for mode in ("direct", "union"):
        key = case + "_" + mode
        z = scores[key]
        cut = float(scores[key + "_cut"][0])
        assert z.shape == (256, 256) and np.isfinite(z).all() and not np.any(z == cut)
        selected = z > cut
        hit.append(selected)
        totals[mode] = [int((selected & reference).sum()), int((selected & ~reference).sum())]
    direct, paired = hit
    changed = (direct ^ paired) & reference
    integral = np.pad(changed, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    width = 64
    values = (integral[width:, width:] - integral[:-width, width:]
              - integral[width:, :-width] + integral[:-width, :-width])
    r, c = np.unravel_index(values.argmax(), values.shape)
    region = np.s_[r:r + width, c:c + width]
    any_call = (direct | paired)[region]
    return dict(frame_tp_fp=totals, n_crack=int(reference.sum()), xywh=list(map(int, [c, r, width, width])),
                n_local=int(reference[region].sum()), changed_hits=int(values.max()),
                local_hit_ids=np.flatnonzero(any_call & reference[region]).tolist())


def collect(folder):
    with np.load(folder / "historic_display.npz", allow_pickle=False) as records, \
         np.load(folder / "carrier_maps.npz", allow_pickle=False) as maps:
        assert np.array_equal(records["slots"], maps["slots"])
        # Select on known insertion geometry, ignoring all predictions and labels.
        cores = records["known"][:, :, 0]
        counts = (cores[:, 0] & cores[:, 1]).sum(axis=(1, 2))
        j = int(counts.argmax())
        a, b = cores[j]
        assert (len(cores), j, int(records["slots"][j]), counts[j]) == (12, 5, 371, 185)
        labels = archived_mask("cfd/train/000054")
        assert np.array_equal(labels, records["old_ref"])
        original_outside = labels & ~(a | b)
        score_a, score_b = maps["responses"][j]
        agreed = original_outside & (score_a > 0) & (score_b > 0)
        assert not np.any(records["influence"][j, :, 0] & agreed)
        assert agreed[131, 185] and maps["base"][131, 185] > 8
        # The current example illustrates conflicting scores, conditional on the chosen pair.
        assert original_outside[122, 135]
        assert not records["influence"][j, :, 0, 122, 135].any()
        assert score_a[122, 135] > 0 > score_b[122, 135]
        other = (score_a > 0) & (score_b > 0) & ~(a | b | labels)
        assert (original_outside.sum(), agreed.sum(), other.sum()) == (578, 156, 17)
        info = dict(slots=records["slots"], overlaps=counts, base=maps["base"], responses=maps["responses"][j],
                    known=cores[j], n_crack=labels.sum(), outside=original_outside.sum(), agreed=agreed.sum(),
                    other=other.sum())
        outputs = {}
        tests = {}
        for case, uid in CASES.items():
            ref = archived_mask(uid)
            assert np.array_equal(ref, records[case + "_reference"])
            tests[case] = match(case, records, ref)
            for mode in ("direct", "union", "H"):
                for field in ("", "_cut"):
                    k = case + "_" + mode + field
                    outputs[k] = records[k]
        return {"historical.npz": outputs, "carrier_maps.npz": info}, tests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="private archive directory")
    parser.add_argument("--save", type=Path, help="create a new output directory instead of comparing")
    a = parser.parse_args()
    archives, tests = collect(a.work)
    if a.save:
        a.save.mkdir(parents=True, exist_ok=False)
        for filename, arrays in archives.items():
            np.savez_compressed(a.save / filename, **arrays)
        (a.save / "local_calls.json").write_bytes((json.dumps(tests, indent=1) + "\n").encode("utf8"))
    else:
        data = Path(__file__).resolve().parent / "data"
        for filename, arrays in archives.items():
            with np.load(data / filename, allow_pickle=False) as saved:
                assert set(arrays) == set(saved.files)
                for k, v in arrays.items():
                    assert np.array_equal(v, saved[k]), k
        assert tests == json.loads((data / "local_calls.json").read_text(encoding="utf8"))
        print("Scores, core geometry and local positive calls match Figs. 2 and 3.")


if __name__ == "__main__":
    main()
