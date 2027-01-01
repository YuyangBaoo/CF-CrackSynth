"""Choose within-survey examples from independent gains and losses in three operating metrics."""
from pathlib import Path
import csv
import numpy as np
from point_checks.panels import Archive
from estimates import samples, block


def case(k, dest):
    rows, sites, replies = samples(k,0)
    stats = np.load(Path("statistics")/k/"d0.npz")
    counts = stats["sizes"][:,0][:,[0,2]].sum(-2)
    truth = stats["posneg"][:,0]
    dice = 2*counts[...,2]/np.maximum(1,truth[:,None]+counts[...,2]+counts[...,3])
    gain = dice[:,1]-dice[:,0]
    delta = counts[:,1]-counts[:,0]
    details = []
    with Archive(Path("../data/datasets"),k,verify=True) as ar:
        for sign,group in [(1,"gain"),(-1,"loss")]:
            take = (truth>0)&(sign*delta[:,2]>0)&(sign*delta[:,3]<0)&(sign*delta[:,1]<0)
            if not take.any():
                continue
            mid = np.median(gain[take])
            i = int(np.argmin(np.where(take,np.abs(gain-mid),np.inf)))
            row = rows[i]
            ref = ar.reference(row)
            rgb = np.array(ar.photo(row))
            loc = sites[i]
            held = np.zeros(ref.shape,bool)
            held.ravel()[loc.pixel] = True
            with np.load(block(k,0,i//32*32)) as b:
                direct = b["base0"][i%32]
                update = b["map0"][i%32]
            cutoff = int(stats["cut"][i,0])
            np.savez_compressed(dest/(k+"_"+group+".npz"),rgb=rgb,reference=ref,checked=held,
                                base=direct,update=update,cutoff=cutoff,uid=row["uid"])
            values = dict(panel=k,kind=group,index=i,uid=row["uid"],candidates=int(take.sum()),
                          median=mid,delta=gain[i],cutoff=cutoff)
            for r,name in enumerate(("base","update")):
                for col,x in zip(("n","false","tp","fp","fn","dice"),[*counts[i,r],truth[i]-counts[i,r,2],dice[i,r]]):
                    values[name+"_"+col] = x
            details.append(values)
    return details


if __name__ == "__main__":
    dest = Path("examples")
    dest.mkdir(exist_ok=True)
    meta = case("afri",dest)
    with (dest/"selection.csv").open("w",encoding="utf8",newline="") as f:
        w = csv.DictWriter(f,list(meta[0]))
        w.writeheader()
        w.writerows(meta)
