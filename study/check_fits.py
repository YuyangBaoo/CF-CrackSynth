"""Check released model tensors against the corresponding fit records, on CPU."""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from check_weights import state_digest
from extract_release import verify

HERE = Path(__file__).resolve().parent
COUNTS = {"common": 9, "controls": 21, "mechanism": 15, "one_main": 6,
          "one_abl": 15, "one_ctrl": 12, "tut_oracle": 24, "carrier": 25}


def table(file):
    with (HERE / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def record(file):
    return json.loads((HERE / file).read_text(encoding="utf-8"))


def packages():
    files = {f"{kind}_{i}.zip" for kind in COUNTS if kind != "carrier"
             for i in range(5)}
    files.update(f"carrier_{i}_{j}.zip" for i in range(5) for j in range(3))
    hashes = {r["file"]: r["sha256"] for r in table("archives.csv") if r["file"] in files}
    if set(hashes) != files:
        raise ValueError("Incomplete model archive list")
    return hashes


def records(family):
    if family == "carrier":
        return {r["key"]: r for r in table("carrier_tests/inventory.csv")}
    if family == "mechanism":
        return record("evaluation/scoring.json")["mechanism"]["models"]
    if family == "tut_oracle":
        return record("follow_checks/label_states.json")["states"]
    if family.startswith("one_"):
        return record("one_view/one_states.json")
    return record("registration/models.json")["common"]


def validate(fit, row, raw, group, path, filename):
    key = path.stem
    expected = f"{key[0]}_{fit['seed']}_{fit['arm']}"
    if key != expected or row["source"] != fit["source"] or row["arm"] != fit["arm"]:
        raise ValueError("Model identity mismatch for " + key)
    if int(row["seed"]) != fit["seed"] or fit["view"] != "hybrid":
        raise ValueError("Schedule or input mismatch for " + key)
    if group == "carrier":
        digest, state = row["fit_sha256"], row["state"]
        if (row["archive"], row["location"], row["anchor"]) != (
                filename, path.parts[0], fit["anchor"]):
            raise ValueError("Restoration record mismatch for " + key)
    else:
        digest, state = row["record"], row["tensor"]
        val = fit["source_val"]
        if (row["cut"], row["calibration"], row["view"]) != (
                val["threshold"], val["uid_digest"], fit["view"]):
            raise ValueError("Calibration mismatch for " + key)
    if hashlib.sha256(raw).hexdigest() != digest or fit["state"] != state:
        raise ValueError("Record digest mismatch for " + key)


@contextmanager
def checked_package(path):
    """Verify the entire ZIP before reading records or deserializing any tensors."""
    hashes = packages()
    if path.name not in hashes:
        raise ValueError("Expected an original model ZIP listed in study/archives.csv")
    verify(path, hashes[path.name])
    if path.stem.startswith("carrier_"):
        family, source, _ = path.stem.split("_")
    else:
        family, source = path.stem.rsplit("_", 1)
    index = records(family)
    fits = {}
    with zipfile.ZipFile(path) as z:
        for member in z.namelist():
            p = PurePosixPath(member)
            if p.suffix != ".json" or p.parent.name != "fit":
                continue
            if p.stem in fits or not p.stem.startswith(source + "_"):
                raise ValueError("Unexpected fit record " + member)
            raw = z.read(member)
            fit = json.loads(raw)
            validate(fit, index[p.stem], raw, family, p, path.name)
            name = p.parent.parent / "weights" / (fit["state"] + ".pt")
            fits[p.stem] = (fit, name.as_posix())
        tensors = sorted(n for n in z.namelist() if n.endswith(".pt"))
        if len(fits) != COUNTS[family] or tensors != sorted(n for _, n in fits.values()):
            raise ValueError("Inconsistent fit and tensor lists in " + path.name)
        yield z, fits


def verified_state(archive, entry):
    import torch
    fit, name = entry
    with io.BytesIO(archive.read(name)) as data:
        state = torch.load(data, map_location="cpu", weights_only=True)
    if not all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Non-finite or unexpected parameter in " + name)
    if state_digest(state) != fit["state"]:
        raise ValueError("Incorrect tensor digest for " + name)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="ZIP files or flat folders of ZIPs")
    parser.add_argument("--all", action="store_true", help="Require all 50 model ZIPs.")
    args = parser.parse_args()
    wanted = packages()
    selected = {}
    for p in args.paths:
        paths = [p / name for name in wanted if (p / name).is_file()] if p.is_dir() else [p]
        for path in paths:
            if path.name not in wanted or path.name in selected:
                parser.error("Unknown or repeated model ZIP " + path.name)
            selected[path.name] = path
    if not selected or (args.all and selected.keys() != wanted.keys()):
        parser.error("Missing model archives. See study/archives.csv.")
    import torch
    torch.set_num_threads(1)
    count = total = 0
    for path in selected.values():
        with checked_package(path) as (z, fits):
            for entry in fits.values():
                total += len(verified_state(z, entry))
                count += 1
            print(path.name, len(fits), "model states checked", flush=True)
    if args.all and count != 885:
        raise ValueError("Unexpected total count")
    print(f"Verified {count} model records and {total} tensors in {len(selected)} ZIPs.")


if __name__ == "__main__":
    main()
