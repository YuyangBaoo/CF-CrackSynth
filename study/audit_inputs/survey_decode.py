"""Reader amendment for three monochrome CTCD BMPs only.

The original reader is unchanged and is still applied to every other mask.
Use a fixed midpoint, as in the earlier grayscale edge convention. This
is an analysis convention for the released files, not a provider claim.
"""
from pathlib import Path
import hashlib
import sys
import numpy as np

import survey_inputs as original

GRAY = {
    "775-2": "987e559651134b53982d9dd2c54fab06c0ba3fc7d932768edf79b714e29d1ea9",
    "775-3": "65a1ebca758a56df7885c6d3c9c8225142973dd21279bb0455f2e5a2c6236659",
    "775-4": "4d12d6bc579d22dd7a9dd662652f8ffe59396fb2d2badaa91706a374deece533",
}


def install(base="inputs"):
    assert original.digest(Path(original.__file__)) == (
        "85a7cc2cefee49ba692977c32658d6b0816d99e4a9536fa076eedd95d640b3fa"
    )
    assert {r["uid"]: r["mask_id"] for r in original.roster()
            if r["collection"] == "tunnel" and r["uid"] in GRAY} == GRAY
    known = set()
    for sha in GRAY.values():
        path = Path(base) / "tunnel" / (sha + ".bmp")
        assert original.digest(path) == sha
        with original.Image.open(path) as im:
            assert im.mode == "RGB" and im.format == "BMP" and im.size == (256, 256)
            x = np.asarray(im)
            assert np.all(x == x[..., :1])
            assert x.min() == 0 and x.max() == 255 and np.any((x > 0) & (x < 255))
            known.add(hashlib.sha256(im.tobytes()).hexdigest())
    assert len(known) == 3
    previous = original.binary

    def reader(im):
        try:
            return previous(im)
        except ValueError:
            if (im.mode == "RGB" and im.format == "BMP" and im.size == (256, 256)
                    and hashlib.sha256(im.tobytes()).hexdigest() in known):
                return np.asarray(im)[..., 0] >= 128
            raise

    original.binary = reader


def build(out, base="inputs", decoded="decoded", panels="new_panels"):
    install(base)
    original.build(out, base, decoded, panels)


if __name__ == "__main__":
    build(*sys.argv[1:])
