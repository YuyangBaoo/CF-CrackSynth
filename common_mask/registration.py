"""Confirm image identity and registration metadata, without model outputs."""
from pathlib import Path, PurePosixPath as Name
from collections import Counter
from io import BytesIO
from PIL import Image
import base64
import csv
import json
from point_checks.files import digest, file_sha, read, save, verify
from point_checks.history import color_key
from collections_data import ORDER, Source


def records(k):
    idx = Path("surveys") / k / "index.json"
    verify(idx,read("surveys/photo_seal.json")[k])
    index = read(idx)
    rows = index["rows"]+index["excluded"]
    n = len(index["rows"])
    with Source(Path("sources"),k) as src:
        assert len(src.pairs()) == len(rows)
        def check(row):
            photo = src.content(row["image"])
            reference = src.content(row["label"])
            with Image.open(BytesIO(photo)) as im:
                im = im.convert("RGB")
                assert im.size == (row["w"],row["h"])
                assert color_key(im) == row["uid"]
            result = dict(panel=k,image=row["image"],label=row["label"],uid=row["uid"],
                          image_sha=digest(photo),label_sha=digest(reference),embedded="n/a",path="n/a")
            if k=="xu":
                item = json.loads(reference.decode("utf-8-sig"))
                p = Name(str(item.get("imagePath","")).replace(chr(92),"/"))
                result["path"] = "agree" if p.name==Name(row["image"]).name else "other"
                data = item.get("imageData")
                if data:
                    original = base64.b64decode(data)
                    if original==photo:
                        result["embedded"] = "byte"
                    else:
                        with Image.open(BytesIO(original)) as embedded:
                            result["embedded"] = "rgb" if color_key(embedded.convert("RGB"))==row["uid"] else "different"
                else:
                    result["embedded"] = "absent"
            return result
        info = [check(row) for row in rows]
    accepted = {a["uid"]:a for a in info[:n]}
    compare = Counter()
    for a in info[n:]:
        if a["uid"] in accepted:
            equal = a["label_sha"]==accepted[a["uid"]]["label_sha"]
            compare["same_bytes" if equal else "different_bytes"] += 1
    summary = dict(candidates=len(rows), retained=n, name=Counter(x["path"] for x in info),
                   embedded=Counter(x["embedded"] for x in info),duplicates=compare)
    return info,summary


def collect():
    rows,sums=[],{}
    for k in ORDER:
        rec,sums[k] = records(k)
        print(k,sums[k],flush=True)
        rows.extend(rec)
    save("registration.json",sums)
    with open("members.csv","w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    collect()
