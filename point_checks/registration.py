"""Extra registration sensitivity for mismatched DenseCrack files.

Keep the primary inventory unchanged. Treat the complete photograph and mask
as coextensive only for this diagnostic. All matching and memberships are
determined without pixel labels or outcomes. Never upsample mask labels.
"""

import argparse
from pathlib import Path

import numpy as np

from .files import array_digest, file_sha, read, save, verify
from .inventory import Earlier, contents
from .panels import Archive


def index(root, previous, primary, dest):
    screen = Earlier(previous)
    panel = "dense"
    entry = read(primary / "photo_seal.json")
    valid = []
    pool = []
    # Pool all accepted primary and secondary images for duplicate removal.
    for name, h in entry.items():
        verify(primary / name / "index.json", h)
        data = read(primary / name / "index.json")
        with Archive(root, name, False) as a:
            for row in data["rows"]:
                ident = name + "/" + row["uid"]
                assert row["uid"] not in screen.original
                screen.original[row["uid"]] = ident
                screen.grid[row["grid"]] = ident
                screen.ids.append(ident)
                pool.append(contents(a, row)[2])
        if name == panel:
            valid = data["rows"]
            extra = [
                row for row in data["excluded"] if row["reason"] == "unconfirmed-registration"
            ]
    screen.T = np.concatenate((screen.T, np.stack(pool)))
    assert len(extra) == 41
    with Archive(root, panel, False) as ar:
        sub = [contents(ar, r) for r in extra]
    for r, (identity, _, _) in zip(extra, sub, strict=True):
        assert r["uid"] == identity["uid"] and r["grid"] == identity["grid"]
        r.pop("reason")
        r.update(rgb_height=r["h"], rgb_width=r["w"], h=r["label_height"], w=r["label_width"])
        assert r["h"] == r["w"] and r["h"] in (256, 2000)
    keep = screen.accept(extra, np.stack([s[2] for s in sub]))
    rows = [extra[i] for i in keep]
    # Add observations to the smallest existing lots, with no other membership changes.
    counts = np.bincount([r["lot"] for r in valid])
    for r in sorted(rows, key=lambda r: r["uid"]):
        j = int(counts.argmin())
        r["lot"] = j
        counts[j] += 1
    x = np.stack([sub[i][1] for i in keep])
    path = dest / panel
    path.mkdir(parents=True, exist_ok=True)
    np.save(path / "rgb.npy", x)
    info = dict(
        panel=panel,
        rows=rows,
        excluded=[r for r in extra if r.get("reason")],
        grid=array_digest(x),
    )
    save(path / "index.json", info)
    save(dest / "photo_seal.json", {panel: file_sha(path / "index.json")})
    print(
        panel,
        "extra",
        len(rows),
        "retained out of",
        len(extra),
        "total",
        len(valid) + len(rows),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ["datasets", "previous", "primary", "extra"]:
        p.add_argument(key, type=Path)
    a = p.parse_args()
    index(a.datasets, a.previous, a.primary, a.extra)
