"""Independent checks of the inputs, thresholds, native counts, and worst-case inequality."""
from pathlib import Path
from hashlib import sha256
import json,argparse
import numpy as np
from results28 import TEST,NAMES,OLD,HISTORICAL,lots
from audit28 import validate


def signature(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def inputs(path,quick=False):
    root=path.parent
    indices={s:root/(s+"28_seal.json")for s in ("photo","sites","answers")}
    ledger={k:read(v)for k,v in indices.items()}
    if not quick:
        pred=root/"predictions28_seal.json"
        cut=root/"thresholds28_seal.json"
        est=root/"tracking28_seal.json"
        assert read(pred)["input"]=={s+"_seal.json":signature(p)for s,p in indices.items()}
        assert read(cut)["predictions"]==signature(pred)and read(est)["fields"]==signature(cut)
    for k in TEST:
        for s,h in ledger.items():
            what="index"if s=="photo"else s
            assert signature(path/f"{k}_{what}.json")==h[k]
        p=read(path/f"{k}_prior.json")
        a=read(path/f"{k}_answers.json")
        b=read(path/f"{k}_sites.json")
        t=read(path/f"{k}_teacher.json")
        assert p["index"]==t["index"]==ledger["photo"][k]
        assert p["n"]==len(read(path/f"{k}_index.json")["rows"])
        assert set(a)==set(b)=={f"both-128-{d}"for d in range(3)}
        for j in b:
            assert b[j]["index"]==p["index"] and b[j]["prior"]==p["values"]
            assert b[j]["sha"]==a[j]["sites"] and b[j]["count"]==a[j]["count"]
        if quick:continue
        for d in range(3):
            for i in range(0,p["n"],32):assert f"{k}/draw{d}/b{i:04d}" in read(pred)["maps"]
            assert signature(path/"cut"/f"{k}{d}.npz")==read(cut)["outputs"][f"{k}/d{d}.npz"]
            for i in range(0,p["n"],32):
                assert f"windows/{k}/b{i:04d}.npz" in read(est)["outputs"]
        assert signature(path/"audit"/(k+".npz"))==read(est)["outputs"]["tracking/"+k+"/result.npz"]
    print("image and response records verified",flush=True)


def check(path,k,d):
    data=path/("dev"if k in OLD else "data")/f"{k}{d}.npz"
    with np.load(data)as f:rec={key:f[key]for key in f.files if key!="hist"}
    v=rec
    assert tuple(v["names"])==NAMES
    g=v["lot"];c=v["cut"]
    count=v["counts"];plus=v["positive"]
    assert np.all(count>=plus)and np.all(plus>=0)
    pos,neg=v["posneg"].T
    if k in TEST:
        with np.load(path/"cut"/f"{k}{d}.npz")as f:
            for key in f.files:np.testing.assert_array_equal(f[key],v[key])
        rows=read(path/f"{k}_index.json")["rows"]
        np.testing.assert_array_equal(g,[r["lot"]for r in rows])
        np.testing.assert_array_equal(pos+neg+count,[r["w"]*r["h"]for r in rows])
        assert count.sum()==read(path/f"{k}_answers.json")[f"both-128-{d}"]["count"]
    num,none,tp,fp=v["sizes"].sum(-2).transpose(4,0,1,2,3)
    assert np.all((tp<=pos[:,None,None,None])&(fp<=neg[:,None,None,None]))
    assert np.all((num>=none)&(tp>=num-none)&(fp>=none))
    assert np.all(tp[...,0]+fp[...,0]==v["marked"])
    assert np.all(c[:,:,0]==0)
    for j,h in enumerate((1,7)):
        assert np.all(v["exposure"][:,:,2*j]==num[:,:,h,0])
        loss=v["exposure"][:,:,2*j+1]
        assert np.all((loss>=0)&(loss<=num[:,:,h,0]))
        assert np.all(num[:,:,h,0]-loss<=num[:,:,0,0])
        assert np.all(none[:,:,h,0]-none[:,:,0,0]<=loss)
    for g_id in range(int(g.max())+1):
        ix=np.flatnonzero(g==g_id)
        if len(ix)==1:
            assert np.all(c[ix]==0)
            continue
        budget=v["marked"][ix,:,0]
        target,low,high,code=v["bracket"][ix,:,1:].transpose(3,0,1,2)
        assert np.all(target==(budget.sum(0)-budget)[:,:,None])
        assert np.all((target==0)|((low<target)&(target<=high)&(low>=0)))
        np.testing.assert_array_equal(c[ix,:,1:],np.where(target==0,32768,code+(2*target<=low+high)))
    if d==0:validate(path,k,v)
    print(k,d,len(g),int(count.sum()),int(plus.sum()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("--prepare",action="store_true")
    a=p.parse_args()
    inputs(a.data,a.prepare)
    for k in (OLD if a.prepare else OLD+TEST):
        for d in range(1 if k in HISTORICAL else 3):check(a.data,k,d)
