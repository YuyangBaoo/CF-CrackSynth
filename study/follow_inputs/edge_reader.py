"""Mechanical gray-edge format extension for two binary stress masks.
Leave the public reader, all cohort checks and the concrete path unchanged.
Use half range for these two opaque grayscale PNG masks only.
"""

from pathlib import Path
import sys, hashlib, io, json, zipfile
from PIL import Image
import numpy as np
import one_reader
from one_identity import digest, load


def edge(y):
    return hashlib.sha256(np.asarray(y.convert("RGBA")).tobytes()).hexdigest()


def read(plan, base, roster, inputs, output, report="distress_native.json"):
    assert digest("one_lock.json") == plan
    assert digest("one_reader.py") == load("one_lock.json")["files"]["one_reader.py"]
    inventory = load(report)
    assert len(inventory["files"]) == 231 and inventory["intermediate"] == 40
    assert all(
        t["grayscale"] and t["alpha_min"] == t["alpha_max"] == 255 for t in inventory["files"]
    )
    assert {v["uid"]: v["nonbinary"] for v in inventory["files"] if v["nonbinary"]} == {
        "C_01661": 19,
        "C_01662": 21,
    }
    known = {}
    [spec] = [r for r in load("one_sources.json") if r["collection"] == "distress"]
    with zipfile.ZipFile(Path(inputs) / "distress" / spec["name"]) as z:
        for row in inventory["files"]:
            if not row["nonbinary"]:
                continue
            raw = z.read("test/masks/" + row["uid"] + ".png")
            assert hashlib.sha256(raw).hexdigest() == row["part"]
            with Image.open(io.BytesIO(raw)) as im:
                a = np.asarray(im.convert("L"))
                ny = np.pad(a, 2, mode="edge")
                ys, xs = np.where((a > 0) & (a < 255))
                assert len(ys) == row["nonbinary"] and im.mode == "RGBA" and im.format == "PNG"
                for i, j in zip(ys, xs):
                    nb = ny[i : i + 5, j : j + 5]
                    assert nb.min() == 0 and nb.max() == 255
                known[edge(im)] = np.bincount(a.ravel(), minlength=256)
    assert len(known) == 2
    previous = one_reader.readmask
    seen = set()

    def resolve(im):
        if im.format == "PNG" and im.mode == "RGBA":
            code = edge(im)
            if code in known:
                assert code not in seen
                seen.add(code)
                a = np.asarray(im.convert("L"))
                n = np.bincount(a.ravel(), minlength=256)
                np.testing.assert_array_equal(n, known[code])
                return a >= 128, n, "PNG gray edge >=128"
        return previous(im)

    one_reader.readmask = resolve
    try:
        one_reader.run(plan, base, roster, inputs, output)
    finally:
        one_reader.readmask = previous
    assert seen == set(known)


if __name__ == "__main__":
    read(*sys.argv[1:])
