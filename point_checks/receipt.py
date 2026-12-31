"""Publish content hashes, group assignment and coverage without photographs or label values."""

import argparse
import csv
from pathlib import Path

from .checks import index
from .design import DATASETS
from .files import digest, file_sha, read, save, verify


def build(surveys, extra, folder):
    folder.mkdir(parents=True, exist_ok=True)
    seals = {}
    with (folder / "inventory.csv").open("w", newline="", encoding="utf8") as out:
        f = csv.writer(out, lineterminator="\n")
        f.writerow(
            [
                "cohort",
                "panel",
                "partition",
                "image_member_sha256",
                "rgb_sha256",
                "group_sha256",
                "lot",
                "width",
                "height",
                "exclusion",
            ]
        )

        def h(txt):
            return digest(txt.encode("utf8")) if txt else ""

        for root, label, panels in [
            (surveys, "survey", DATASETS),
            (extra, "resolution", ("dense",)),
        ]:
            files = {
                name: read(root / (name + "_seal.json"))
                for name in ["photo", "sites", "answers"]
            }
            seals[label] = dict(
                digests={k: file_sha(root / (k + "_seal.json")) for k in files}, panels={}
            )
            for k in panels:
                p = root / k
                verify(p / "index.json", files["photo"][k])
                data = read(p / "index.json")
                for r in data["rows"] + data["excluded"]:
                    f.writerow(
                        [
                            label,
                            k,
                            r.get("split", ""),
                            h(r["image"]),
                            r.get("uid", ""),
                            h(r.get("group", "")),
                            r.get("lot", ""),
                            r.get("w", ""),
                            r.get("h", ""),
                            r.get("reason", ""),
                        ]
                    )
                entry = dict(
                    photo=file_sha(p / "index.json"),
                    n=len(data["rows"]),
                    excluded=len(data["excluded"]),
                    grid=data["grid"],
                )
                for name in ("sites", "answers"):
                    entry[name] = index(p, name)
                seals[label]["panels"][k] = entry
    save(folder / "inputs.json", seals)
    print(file_sha(folder / "inventory.csv"), file_sha(folder / "inputs.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["surveys", "extra", "output"]:
        p.add_argument(k, type=Path)
    args = p.parse_args()
    build(args.surveys, args.extra, args.output)
