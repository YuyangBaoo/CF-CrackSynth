"""Ground-level subset of the fixed provider split. Use only names and split membership.
Keep no absolute paths, image statistics, or metadata about individual labels.
"""

from pathlib import Path
import io, csv, json, hashlib, zipfile, collections, sys


def name(s):
    return s.replace(chr(92), "/").rsplit("/", 1)[-1]


def create(file):
    digest = hashlib.sha256(Path(file).read_bytes()).hexdigest()
    with zipfile.ZipFile(file) as z:
        a = z.read("splits/final_split_all_groups.csv").decode("utf-8-sig")
    keep = ("image_id", "group", "image_path", "mask_path", "split")
    items = [
        {k: name(r[k]) for k in keep}
        for r in csv.DictReader(io.StringIO(a))
        if r["group"] in ("gopro_3ft", "gopro_5ft", "iphone_3ft", "iphone_5ft")
    ]
    assert len(items) == len(set(r["image_id"] for r in items)) == 907

    def key(r):
        return hashlib.sha256(("pairs/dec30/" + r["image_id"]).encode()).hexdigest()

    train = sorted([r for r in items if r["split"] == "train"], key=key)
    test = sorted([r for r in items if r["split"] == "test"], key=lambda r: r["image_id"])
    assert len(train) == 657 and len(test) == 112
    assert collections.Counter(r["group"] for r in test) == dict(
        gopro_3ft=22, gopro_5ft=40, iphone_3ft=30, iphone_5ft=20
    )
    return {"provider_split_sha256": digest, "test": test, "support": train[:64]}


if __name__ == "__main__":
    data = create(sys.argv[1])
    with open(sys.argv[2], "x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    print("Ground", len(data["test"]), len(data["support"]), data["provider_split_sha256"])
