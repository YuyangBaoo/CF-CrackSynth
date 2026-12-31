"""Exercise CSV survey with artificial rasters. Nothing in this test is a field result."""

import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from . import field
from .files import read
from .fit import setup
from .history import color_key
from .proposal import cell_ids


def example(root, folder, device, detector=None, fixed=False):
    rng = np.random.default_rng(722)
    reports = []
    for index, shape in enumerate(((277, 358), (120, 771))):
        yy, xx = np.indices(shape)
        line = abs(yy - (shape[0] // 2 + 14 * np.sin(xx / 29))) < 3
        rgb = np.clip(rng.normal(168, 24, shape) - 90 * line, 0, 255).astype("uint8")
        im = Image.fromarray(rgb).convert("RGB")
        file = root / f"{index}.png"
        im.save(file)
        if detector is not None:
            args = field.from_photo(file, detector, device)
        else:
            z = rng.normal(-2, 1, (5, 256, 256)).astype("float16")
            args = (
                color_key(im),
                shape,
                np.array(im.resize((256, 256), Image.Resampling.BILINEAR)),
                z,
            )
        directory = root / ("fixed" if fixed else "independent") / str(index)
        loc = field.request(directory, *args, 32, 0, fixed)
        table = directory / "checks.csv"
        with table.open() as stream:
            records = list(csv.DictReader(stream))

        def write(values):
            with table.open("w", newline="") as stream:
                wr = csv.DictWriter(stream, field.FIELDS)
                wr.writeheader()
                wr.writerows(values)

        for row in records:
            row["crack"] = int(line[int(row["row"]), int(row["column"])])
        for wrong in (
            records[:-1],
            records + records[:1],
            [dict(row, crack="X") for row in records],
            [dict(row, column=-1) for row in records],
            [dict(row, image="other") for row in records],
        ):
            write(wrong)
            try:
                field.replies(table, args[0], loc)
            except ValueError:
                continue
            raise AssertionError("Unexpected reply accepted")
        write(list(reversed(records)))
        target = field.apply(directory, table, folder, 0, device)
        result = read(target)
        reports.append(target)
        with np.load(target.parent / "grids.npz", allow_pickle=False) as pack:
            output = pack["corrected"].ravel()[cell_ids(shape)] >= 0
        readout = np.array(Image.open(target.parent / "marked.png")) > 0
        inspect = np.array(Image.open(target.parent / "inspected.png")) > 0
        assert inspect.sum() == result["checks"] == len(loc.pixel)
        np.testing.assert_array_equal(np.flatnonzero(inspect), np.sort(loc.pixel))
        assert ("miss_diag" in result) == (not fixed)
        if fixed:
            assert len(records) == 32
        np.testing.assert_array_equal(readout[inspect], line[inspect])
        np.testing.assert_array_equal(readout[~inspect], output[~inspect])
        assert result["marked_unchecked"] == output[~inspect].sum()
        assert result["hits"] == line[inspect].sum()
    lot = field.lot(reports)
    assert np.isclose(
        lot["miss"]["estimated_pixels"], sum(read(p)["miss_estimate"] for p in reports)
    )
    assert ("estimated_squared_error" in lot["miss"]) == (not fixed)
    assert np.isclose(
        lot["estimated_fewer_background_pixels"],
        lot["gain"]["estimated_pixels"] - lot["changed_marked"],
    )
    assert lot["sites"] == 277 * 358 + 120 * 771
    try:
        field.lot(reports + reports[:1])
    except ValueError:
        print(
            "Two-photo test passed, detector active",
            detector is not None,
            "checks",
            lot["checks"],
        )
        return
    raise AssertionError("Duplicate photograph entered lot")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fitted", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--detector", type=Path)
    args = p.parse_args()
    setup(0)
    with TemporaryDirectory() as tmp:
        example(Path(tmp), args.fitted, args.device, args.detector)
        example(Path(tmp), args.fitted, args.device, args.detector, True)
