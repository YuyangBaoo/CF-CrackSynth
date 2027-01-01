"""Recreate the exact screened RGB input from the published path and hash ledger.

Run from this directory. No previous data sets are required for this route.
The optional inventory_new.py route repeats the similarity screening itself.
"""
from pathlib import Path
import argparse
import csv
import shutil
import numpy as np
from PIL import Image
from collections_data import ORDER, Source
from point_checks.files import digest, read, verify, array_digest
from point_checks.history import color_key


def create(data, root):
    ledger = read(data/"photo_seal.json")
    with (data/"members.csv").open("r",encoding="utf8",newline="") as f:
        records = {(s["panel"],s["image"]):s for s in csv.DictReader(f)}
    for k in ORDER:
        path = data/f"{k}_index.json"
        verify(path,ledger[k])
        state = read(path)
        with Source(Path("sources"),k) as src:
            all_pairs = {(r["image"],r["label"]) for r in src.pairs()}
            rows = state["rows"]+state["excluded"]
            assert all_pairs=={(r["image"],r["label"]) for r in rows}
            def load(r):
                member = records[(k,r["image"])]
                assert member["label"]==r["label"] and member["uid"]==r["uid"]
                assert member["image_sha"]==digest(src.content(r["image"]))
                im = src.photo(r)
                assert im.size==(r["w"],r["h"])
                assert color_key(im)==r["uid"] and digest(im.tobytes())==r["rgb"]
                x = np.asarray(im.resize((256,256), Image.Resampling.BILINEAR))
                assert array_digest(x)==r["grid"]
                return x
            block = np.stack([load(row) for row in state["rows"]])
        assert array_digest(block)==state["grid"]
        out = root/k
        out.mkdir(parents=True,exist_ok=True)
        assert not (out/"index.json").exists() and not (out/"rgb.npy").exists()
        np.save(out/"rgb.npy",block)
        shutil.copyfile(path,out/"index.json")
        print(k,len(block),array_digest(block),flush=True)
    shutil.copyfile(data/"photo_seal.json",root/"photo_seal.json")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("--out",type=Path,default=Path("surveys"))
    a=p.parse_args()
    create(a.data,a.out)
