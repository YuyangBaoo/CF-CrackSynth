"""Resolve the public file index. Takes release metadata only. Never opens any image/label file.
The optional DACL support set is drawn before reading the pinned sample file.
"""

import json, hashlib
from pathlib import Path


def get(a):
    return json.loads(Path(a).read_bytes())


def sf(uid):
    return hashlib.sha256(("pairs/dec30/" + uid).encode("utf-8")).hexdigest()


def build(nccd, uk, lsu, dacl):
    rows = []
    for collection, record, obj in [
        ("nccd", 8215100, nccd),
        ("uk", 18458458, uk),
        ("lsu", 22697998, lsu),
    ]:
        assert int(obj["id"]) == record and obj["metadata"]["license"]["id"] == "cc-by-4.0"
        for r in sorted(obj["files"], key=lambda z: z["key"]):
            name = r["key"]
            if collection == "lsu" and name not in (
                "splits.zip",
                "01_ground_gopro.zip",
                "02_ground_iphone.zip",
            ):
                continue
            assert r["checksum"].startswith("md5:")
            rows.append(
                dict(
                    collection=collection,
                    name=name,
                    bytes=r["size"],
                    md5=r["checksum"][4:],
                    urls=[
                        r["links"]["self"],
                        f"https://zenodo.org/records/{record}/files/{name}?download=1",
                    ],
                )
            )
    rev = dacl["sha"]
    assert rev == "7aa4a3e6fd8818d94bdf51b9d02ea0443808f68b"
    hf = f"https://huggingface.co/datasets/Voxel51/dacl10k/resolve/{rev}/"

    def files(kind):
        a = [
            r
            for r in dacl["siblings"]
            if Path(r["rfilename"]).name.startswith("dacl10k_v2_" + kind + "_")
        ]
        return sorted(a, key=lambda x: Path(x["rfilename"]).name)

    tr, va = files("train"), files("validation")
    assert len(tr) == 6935 and len(va) == 975
    training = sorted(tr, key=lambda v: sf(Path(v["rfilename"]).name))[:64]
    annotation = next(v for v in dacl["siblings"] if v["rfilename"] == "samples.json")
    for sub, records in [("bridge_support", training), ("bridge", [annotation] + va)]:
        for r in records:
            p = r["rfilename"]
            path = Path(p)
            assert r["lfs"]["size"] == r["size"]
            rows.append(
                dict(
                    collection=sub,
                    name=path.name,
                    bytes=r["size"],
                    sha256=r["lfs"]["sha256"],
                    urls=[hf + p, hf + p + "?download=true"],
                )
            )
    assert len(rows) == len(set(v["name"] for v in rows)) == 1046
    return rows


if __name__ == "__main__":
    import sys

    files = sys.argv[1:] or ["catalog/meta21", "catalog/meta4", "catalog/meta2", "catalog/meta31"]
    rows = build(*[get(f) for f in files])
    for key in dict.fromkeys(v["collection"] for v in rows):
        x = [r for r in rows if r["collection"] == key]
        print(key, len(x), sum(v["bytes"] for v in x))
    with open("cohort.json", "x", encoding="utf-8", newline="\n") as f:
        json.dump(rows, f, indent=1, sort_keys=True)
