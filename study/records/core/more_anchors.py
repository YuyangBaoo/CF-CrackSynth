"""Proceed source-by-source after the feasibility phase. Never evaluates outcomes."""
from pathlib import Path
import time,sys
import material as m, startup
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('parts');p.add_argument('out',type=Path)
    p.add_argument('--sources',type=int,nargs='+',default=[0,3,2,4,1])
    p.add_argument('--seeds',type=int,nargs='+',default=[1,2])
    p.add_argument('--full',action='store_true')
    a=p.parse_args()
    if not a.full:p.error('Only run after a one-seed assessment')
    start=time.monotonic()
    raw,z=m.open_archive(a.parts)
    with raw,z:
        for s in a.sources:
            for k in a.seeds:
                print('anchor started',m.D[s],k,round(time.monotonic()-start),flush=True)
                startup.fit(z,[s],a.out,k)
                ck,md=startup.load(a.out/m.D[s]/str(k))
                print('anchor verified',m.D[s],k,md['steps'],md['sha256'],round(time.monotonic()-start),flush=True)
                del ck
