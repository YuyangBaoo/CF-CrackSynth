"""Compare R with the upper envelopes of both controls, including randomized threshold mixtures."""
from pathlib import Path
import argparse,json
import numpy as np
from results28 import TEST,NAMES,OLD,HISTORICAL,NEW,point
from roc_hull import hull,chain,gaps,summarise,envelope,empirical

def merged(chain_list):
    report=summarise([x[0]for x in chain_list])
    report["at_1"]=float(np.mean([x[1]for x in chain_list]))
    return report


def run(data,historical):
    groups={}
    panels=OLD if historical else TEST
    block=([("historical",HISTORICAL),("previous",NEW[:3]),("previous_all",NEW)]
        if historical else [("primary",TEST[:2]),("all",TEST)])
    for k in panels:
        trials=[[],[]]
        for d in range(1 if k in HISTORICAL else 3):
            with np.load(data/("dev" if historical else "data")/(k+str(d)+".npz")) as f:
                h=f["hist"].sum(0)
            for fit in h:
                roc=chain(fit[7])
                value=point(fit[7])["r1"]
                assert abs(value-empirical(roc,1))<1.e-7
                for i in (0,1):
                    bound=hull(fit[i])
                    trials[i].append((gaps(bound,roc),value-envelope(bound,1)))
        groups[k]=trials
    for key,subset in block:
        groups[key]=[sum([groups[k][i] for k in subset],[]) for i in (0,1)]
        print(key,*(merged(a) for a in groups[key]))
    return {k:{NAMES[i]:merged(a)for i,a in enumerate(rows)}for k,rows in groups.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("data",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--historical",action="store_true")
    args=p.parse_args()
    ans=run(args.data,args.historical)
    args.output.write_text(json.dumps(ans,indent=1,allow_nan=False)+"\n",encoding="utf8")
