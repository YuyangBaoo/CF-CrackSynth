"""Prepare the Paired records and final weights from five read-only model archives."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from contrast_check import SOURCES, read_archive


def place(archive, member, output, verify_only):
    buf = hashlib.sha256()
    with archive.open(member) as z:
        for chunk in iter(lambda: z.read(512 * 1024), b""):
            buf.update(chunk)
    if verify_only:
        return
    if output.exists():
        with output.open("rb") as f:
            if hashlib.file_digest(f, "sha256").digest() != buf.digest():
                raise FileExistsError(output)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with archive.open(member) as z, output.open("xb") as f:
        shutil.copyfileobj(z, f, 512 * 1024)
    with output.open("rb") as f:
        assert hashlib.file_digest(f, "sha256").digest() == buf.digest()


def prepare(study, archives, workspace, verify_only):
    models = json.loads((study / "registration/models.json").read_bytes())["common"]
    for j, src in enumerate(SOURCES):
        with read_archive(study, archives / f"common_{j}.zip") as z:
            for seed in range(3):
                head = f"{j}_{seed}_"
                key = head + "union"
                member = f"fit/{key}.json"
                rec = json.loads(z.read(member))
                assert rec["source"] == src and rec["seed"] == seed and rec["arm"] == "union"
                assert rec["anchor"] == models[head + "source"]["tensor"]
                assert rec["state"] == models[key]["tensor"]
                name = rec["state"] + ".pt"
                assert len(name) == 67 and "/" not in name and "\\" not in name
                place(z, member, workspace / "common" / member, verify_only)
                place(z, "weights/" + name, workspace / "frozen" / name, verify_only)
        print("Verified", src, flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable Python assertions")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--archives", type=Path, required=True)
    target = ap.add_mutually_exclusive_group(required=True)
    target.add_argument("--verify-only", action="store_true")
    target.add_argument("--workspace", type=Path)
    args = ap.parse_args()
    prepare(args.study, args.archives, args.workspace or Path.cwd(), args.verify_only)
