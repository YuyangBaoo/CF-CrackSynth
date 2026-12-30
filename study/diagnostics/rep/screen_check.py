"""Recover exact teacher maps for the illustration and verify all screening counts.
The packed files contain only predictions on images from IBM CiF.
"""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(sys.argv[1]).resolve()
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'core')]
import numpy as np,scenes,trainlab as tl,matrix,anchors
def main():
    ready=tl.read(ROOT/'panelcache'/'ready.json')
    lock=tl.read(ROOT/'freeze.json')
    ref=tl.read(ROOT/'panelresults'/'teachers.json')
    xx=[];labels=[]
    for a in ready['items']:
        with np.load(ROOT/'panelcache'/('%05d'%a['i'])/'crop.npz',allow_pickle=False)as f:
            xx.append(f['x']);labels.append(f['code'])
    xx=np.stack(xx);vv=[]
    for i,s in enumerate(tl.D):
        anchors.setup(0)
        state=tl.get_state(ROOT/'models',lock['models']['A/'+s+'_to_cif/anchor/0']['model'])
        pred=scenes.get_preds(state,xx,True,'cuda')
        v=np.stack([scenes.safe(q)for q in pred])
        for j,(entry,code)in enumerate(zip(ready['items'],labels,strict=True)):
            mask=v[j]&(code<8)
            y=(code&7)>0
            assert ref[480*i+j]==dict(source=s,uid=entry['meta']['uid'],Y=int(y.sum()),V=int(mask.sum()),YV=int((y&mask).sum()),valid=int((code<8).sum()))
        vv.append(np.packbits(v,axis=2))
        print('counts identical',s,len(v),flush=True)
    np.savez_compressed(HERE/'data'/'screen.npz',eligibility=np.stack(vv),sources=tl.D,ids=[x['meta']['uid'] for x in ready['items']])
    # Use an actual screened adaptation window with a separately sourced
    # demonstration mask. No new images or labels enter optimization.
    t,rgb=matrix.cache_cif(ROOT/'cif_rgb')
    s=tl.D[0]
    ck={i:tl.get_state(ROOT/'models',lock['models'][f'A/{s}_to_cif/anchor/{i}']['model'])for i in range(2)}
    (uids,photos,eligible,teacher),ranks=scenes.select(rgb,t,ck)
    rank=tl.read(ROOT/'models'/'A'/(s+'_to_cif')/'rank.json')
    assert ranks==rank['ranks']
    np.savez_compressed(HERE/'data'/'screen_train.npz',ids=uids,eligible=np.packbits(eligible,axis=2),teacher=teacher)
    print('actual training screen',len(uids),flush=True)
if __name__=='__main__':main()
