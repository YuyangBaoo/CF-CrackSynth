"""Extend the earlier orientation screen with all 5,577 preceding candidate photographs."""
from pathlib import Path
import json
import hashlib
import csv
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import numpy as np
from PIL import Image
from point_checks.history import color_key,sketch
from point_checks.files import read,verify,array_digest,digest,file_sha,save
from inventory_new import historical
from collections_data import Source as Previous,ORDER as EARLY
from final_sources import ORDER,Source

D=Path("common_mask")
V=Path("surveys")


def info(src,r):
    im=src.photo(r)
    x=np.asarray(im.resize((256,256),Image.Resampling.BILINEAR))
    r.update(uid=color_key(im),grid=array_digest(x),rgb=digest(im.tobytes()),w=im.width,h=im.height)
    return x,sketch(im)


def extend():
    u,g,q=[],[],[]
    for k in EARLY:
        f=D/"surveys"/k/"index.json"
        verify(f,read(D/"surveys/photo_seal.json")[k])
        manifest=read(f)
        with Previous(D/"sources",k) as src:
            for r in manifest["rows"]+manifest["excluded"]:
                v=dict(r)
                _,sm=info(src,v)
                assert v==r
                u.append(r["uid"]);g.append(r["grid"]);q.append(sm)
        print(k,"checked",len(u),flush=True)
    assert len(u)==5577
    np.savez_compressed("prior28.npz",uid=u,grid=g,sketch=np.stack(q))
    print(file_sha("prior28.npz"),flush=True)


def indexer():
    idx=historical(D)
    with np.load("prior28.npz")as z:
        assert len(z["uid"])==5577
        for u,g in zip(z["uid"].tolist(),z["grid"].tolist()):
            key="prior/"+u
            idx.ids.append(key)
            idx.original[u]=key
            idx.grid[g]=key
        idx.T=np.vstack((idx.T,z["sketch"]))
    assert len(idx.T)==len(idx.ids)==31209
    return idx


def release_pics(count):
    idx=indexer()
    with (D/"overlap"/"rgb.csv").open(encoding="utf8",newline="")as f:
        synth={r["rgb"]:r["uid"] for r in csv.DictReader(f)}
    checksums={}
    for k in ORDER[:count]:
        label=V/k
        label.mkdir(exist_ok=True,parents=True)
        with Source(Path("sources"),k) as src:
            pics=src.pairs()
            data=[]
            # Read sequentially from each archive. Decode up to 128 at a time.
            for j in range(0,len(pics),128):
                part=pics[j:j+128]
                im=[src.photo(r) for r in part]
                def convert(p):
                    r,a=p
                    x=np.asarray(a.resize((256,256),Image.Resampling.BILINEAR))
                    r.update(uid=color_key(a),grid=array_digest(x),rgb=digest(a.tobytes()),w=a.width,h=a.height)
                    return x,sketch(a)
                with ThreadPoolExecutor(4)as p:
                    data.extend(p.map(convert,zip(part,im)))
            dropped=src.excluded.copy()
        new=[];emb=[]
        for row,im in zip(pics,data):
            if row["rgb"] in synth:
                row.update(reason="equal-synthetic",match=synth[row["rgb"]])
                dropped.append(row)
            else:new.append(row);emb.append(im)
        choose=idx.accept(new,np.stack([v[1]for v in emb]))
        dropped.extend(r for r in new if r.get("reason"))
        accepted=[new[i] for i in choose]
        assert len(accepted)+len(dropped)==len(pics)+len(src.excluded)
        groups={g:i for i,g in enumerate(sorted({r["group"] for r in accepted}))}
        for r in accepted:r.update(lot=groups[r["group"]])
        a=np.stack([emb[i][0] for i in choose])
        doc=dict(panel=k,rows=accepted,excluded=dropped,grid=array_digest(a))
        path=label/"index.json"
        if path.exists():
            assert doc==read(path) and array_digest(np.load(label/"rgb.npy",mmap_mode="r"))==doc["grid"]
        else:
            np.save(label/"rgb.npy",a)
            save(path,doc)
        checksums[k]=file_sha(path)
        print(k,len(accepted),len(groups),Counter(r["reason"] for r in dropped),
              Counter(r["family"] for r in accepted),flush=True)
    if count==len(ORDER):
        save(V/"photo_seal.json",checksums)
        print("photo",file_sha(V/"photo_seal.json"))


def names():
    for k in ORDER:
        with Source(Path("sources"),k) as src:
            z=src.pairs()
            print(k,len(z),len(src.excluded))


if __name__=="__main__":
    if sys.argv[1]=="extend":extend()
    elif sys.argv[1]=="photos":release_pics(int(sys.argv[2]))
    else:names()
