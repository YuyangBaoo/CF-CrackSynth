"""Format verification before generating any predicted maps."""
from collections import Counter
import io
from pathlib import Path
from PIL import Image
from collections_data import ORDER, Source
from point_checks.files import read, save

def check(root):
    info = {}
    for k in ORDER:
        count = Counter()
        examples = {}
        with Source(root / "sources", k) as src:
            index = read(root / "surveys" / k / "index.json")
            for r in index["rows"] + index["excluded"]:
                if k == "xu":
                    for s in src.polygons(r):
                        key = str((s["label"], s["shape_type"], len(s["points"]) < 3))
                        count[key] += 1
                        examples.setdefault(key, r["label"])
                else:
                    with Image.open(io.BytesIO(src.content(r["label"]))) as im:
                        if im.size != (r["w"], r["h"]):
                            key = str(("size", im.size, r["w"],r["h"]))
                        else:
                            key = str((im.mode,im.format))
                        count[key] += 1
                        examples.setdefault(key, r["label"])
        info[k] = {"format":count, "sample_key":examples}
        print(k,count.most_common(10))
    save(root / "formats.json", info)
if __name__ == "__main__":
    check(Path("."))
