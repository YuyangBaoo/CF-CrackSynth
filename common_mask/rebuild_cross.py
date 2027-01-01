"""Adapter for earlier operating maps used by factor.py and factor_scores.py."""
from pathlib import Path
import argparse,sys
import numpy as np
from point_checks import checks,inventory,context_fit,priors
from point_checks.files import array_digest,seq,file_sha,Maps,save
from coherent import load
from estimates import OLD
from paired_replay.model_update import predict_draw

DATA=Path("../data")


def run(a):
    en,heads=load(DATA,range(3))
    networks={}
    for seed,(_,head) in heads.items():
        other=context_fit.restore(DATA/"routed","omit",seed)
        networks[seed]={"return":head,"drop":head,"omit":other}
    log=Path("../out/independent")
    cache=Path("../scratch/independent")
    out={}
    for k in OLD:
        p=DATA/"surveys"/k
        rows,rgb=inventory.load(p)
        loc,t=checks.get(p,"both-128-0",rows)
        prior=priors.get(p)
        root=DATA/"quota"/k
        g=np.load(root/"count-128-0.npy",mmap_mode="r")
        assert array_digest(g)==checks.index(root,"sites")["count-128-0"]["layout"]
        for b in seq(len(rows),32):
            code=k+"/b%04d"%b.start
            items=Maps(cache/code)
            path=log/(code+".json")
            assert not path.exists()
            for s,(dec,_)in heads.items():
                scans=[]
                for i in range(b.start,b.stop,4):
                    sl=slice(i,min(i+4,b.stop))
                    scans.append(predict_draw(en,dec,networks[s],np.array(rgb[sl]),
                            np.array(prior[sl]),loc[sl],t[sl],g[sl]))
                    if a.probe:break
                for key in ("all","eight","return"):
                    items.store(key+"_"+str(s),np.concatenate([r[key]for r in scans]))
            if a.probe:
                print("one batch",sorted(items.seals),flush=True)
                return
            save(path,dict(seals=items.seals))
            out[code]=file_sha(path)
            print(code,flush=True)
    save(log/"seal.json",dict(ledgers=out))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--probe",action="store_true")
    run(p.parse_args())
