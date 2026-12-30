"""Numerical displays of pairs 15 and 50. Never export a donor contour.

Readouts are one row of channel sums with weights and domains, or a bounding
rectangle and counts. Coordinates in the data file are zero based and inclusive.
For figures only, the two provider backgrounds suffice. A full comparison of the
new measurements with reconstructed arrays additionally needs the donor inputs.
"""
from pathlib import Path
import csv,hashlib,json,sys
import numpy as np

R=Path(__file__).resolve().parent
RECORD=R/'profiles'/'measurements.json'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(x):return hashlib.sha256(x.tobytes()).hexdigest()
def pair(number):
    with (R/'data/external_pairs.csv').open(encoding='utf-8-sig',newline='')as f:
        [v]=[x for x in csv.DictReader(f) if x['bank']=='C/cracktree260' and int(x['number'])==number]
    with np.load(R/'data/external_masks.npz',allow_pickle=False)as z:
        eligible=np.unpackbits(z['placement'][int(v['v_index'])],axis=1).astype(bool)
    assert eligible.shape==(256,256)
    return v,eligible
def measured(folder,number):
    v,eligible=pair(number)
    receipt=read(folder/str(number)/'receipt.json')
    assert all(str(receipt[k])==str(s)for k,s in v.items())
    with np.load(folder/str(number)/'training_arrays.npz',allow_pickle=False)as z:
        arrays={k:z[k] for k in z.files}
    fingerprint=hashlib.sha256(b''.join(arrays[k].tobytes()for k in ('images','core','support','nuisance','placement','edge'))).hexdigest()
    assert fingerprint==v['fingerprint']==receipt['reconstructed_sha256']
    assert np.array_equal(eligible,arrays['placement'])
    core=arrays['core'];support=arrays['support']
    native,edited=arrays['images'][:2]
    changed=np.any(native!=edited,axis=2)
    assert not (core&~support).any() and not (support&~eligible).any() and not (changed&~support).any()
    totals=dict(eligible=int(eligible.sum()),core=int(core.sum()),support=int(support.sum()),
                changed=int(changed.sum()),exterior=int((eligible&~support).sum()))
    part=dict(pair_number=number,background=v['background_id'],fingerprint=fingerprint,totals=totals)
    if number==15:
        row,col=np.nonzero(core)
        bb=[int(col.min()),int(row.min()),int(col.max()),int(row.max())]
        g=4*np.arange(256)+2
        inside=np.outer(g<int(v['h']),g<int(v['w']))
        part.update(box=bb,outside_core=int((core&~inside).sum()),outside_support=int((support&~inside).sum()))
    elif number==50:
        r=int(np.median(np.nonzero(core)[0]))
        c=int(np.median(np.nonzero(core[r])[0]))
        span=slice(c-24,c+25)
        assert eligible[r,span].all()
        data=dict(row=r,first=c-24,last=c+24,center=c,
                  native_sum=native[r,span].sum(axis=1).tolist(),edited_sum=edited[r,span].sum(axis=1).tolist(),
                  native_weight=(1+arrays['edge'][r,span].astype(int)).tolist(),
                  region=np.where(core[r,span],2,np.where(support[r,span],1,0)).tolist())
        part.update(profile=data)
    else:raise ValueError(number)
    return part
def check():
    data=read(RECORD)
    assert set(data)=={'15','50'}
    for key,v in data.items():
        source,eligible=pair(int(key))
        assert v['pair_number']==int(key)and source['fingerprint']==v['fingerprint']
        assert v['background']==source['background_id']
        u=v['totals']
        assert u['eligible']==eligible.sum()==u['exterior']+u['support']
        assert u['core']<=u['support'] and 0<u['changed']<=u['support']
    v=data['15']
    assert v['box']==[168,153,240,239]and v['outside_support']==v['totals']['support']==1420
    assert v['outside_core']==v['totals']['core']==292
    t=data['50']['profile']
    assert (t['row'],t['first'],t['center'],t['last'])==(177,164,188,212)
    assert set(t['native_weight'])=={1,2}and set(t['region'])=={0,1,2}
    assert {len(t[q])for q in ('native_sum','edited_sum','native_weight','region')}=={49}
    for x,y,region in zip(t['native_sum'],t['edited_sum'],t['region'],strict=True):
        assert 0<=x<=765 and 0<=y<=765 and (region or x==y)
    return data
def load(folder,number):
    v,eligible=pair(number)
    result=check()[str(number)]
    if (folder/str(number)/'training_arrays.npz').is_file():
        assert measured(folder,number)==result
        with np.load(folder/str(number)/'training_arrays.npz',allow_pickle=False)as z:
            image=z['images'][0]
    else:image=np.load(folder/str(number)/'native.npy',allow_pickle=False)
    assert sha(image)==v['grid_sha256']
    if number==50:
        t=result['profile']
        assert image[t['row'],t['first']:t['last']+1].sum(axis=1).tolist()==t['native_sum']
    return v,eligible,image,result
def backgrounds(records,provider,folder):
    sys.path.insert(0,str(R))
    import replay_external as replay
    from padding_photo import recover
    replay.setup(records)
    check()
    for number in [15,50]:
        v,_=pair(number)
        dest=folder/str(number)
        dest.mkdir(parents=True,exist_ok=True)
        x=replay.get_image(v,provider/v['image'])
        if not (dest/'training_arrays.npz').is_file():
            np.save(dest/'native.npy',x,allow_pickle=False)
        if number==15:recover(provider,dest,descriptor=v)
        load(folder,number)
        print('Verified native background',v['background_id'])
def main():
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    if len(sys.argv)==5 and sys.argv[1]=='backgrounds':backgrounds(*[Path(f).resolve()for f in sys.argv[2:]])
    elif len(sys.argv)==3 and sys.argv[1]=='check':
        folder=Path(sys.argv[2])
        assert {str(i):measured(folder,i)for i in (15,50)}==check()
        print('Matched both measurements to complete pair reconstructions.')
    else:raise SystemExit('Usage: view_profiles.py backgrounds RECORDS TRAIN CASES  or  view_profiles.py check CASES')
if __name__=='__main__':main()
