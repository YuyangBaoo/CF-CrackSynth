"""Exercise the complete fit interface at a single seed, no test access."""
import sys
from pathlib import Path
import trainlab as tl, material as m, matrix, startup
if __name__=='__main__':
    parts,anchors,dev,out,cache=sys.argv[1:6]
    r,z=m.open_archive(parts)
    with r,z:
        s=m.D[3]
        ids,xy=matrix.samples(z,s,labeled=True)
        state,meta=startup.load(Path(anchors)/s/'0')
        digest=tl.put_state(out,state)
        src=dict(ids=ids,data=xy,models={0:state,1:state},weights={0:digest,1:digest},replay=xy,csf=[])
        # Both ranker and teacher are the single seed in this preflight only.
        for t in [m.D[4],'cif']:
            rgb=matrix.cache_cif(cache) if t=='cif' else matrix.samples(z,t)
            tl.fit_route(out,'A',s,t,matrix.readlock(dev),src,rgb,(0,))
