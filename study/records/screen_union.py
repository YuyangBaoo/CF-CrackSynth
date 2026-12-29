"""Retrospective joint teacher errors on existing CiF audit crops only.
No adaptation, target-dependent selection or changes to primary results.
Run 'replay PROJECT NEW_RECORD [--core DIR]' after reconstructing the first panel.
Run 'tables ARCHIVE NEW_CSV' for the verified numerical calculation."""
from pathlib import Path
import argparse,hashlib,sys,json,csv
import numpy as np
DOMAINS=('cracktree260','crack500','crackls315','cfd','s2ds_crack')
def load(f):
    return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def sha(f):
    with Path(f).open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def member(root):
    records=load(root/'panelresults/teachers.json')
    z={(v['source'],v['uid']):[int(v[k])for k in ('valid','V','Y','YV')]for v in records}
    assert len(records)==len(z)==2400
    return z
def replay(root,output,core,classes=None):
    if classes is not None and classes.exists():raise FileExistsError(classes)
    if output.exists():raise FileExistsError(output)
    sys.path.insert(0,str(core.resolve()))
    import torch,seal3 as sl,trainlab as tl,scenes
    assert tuple(sl.D)==DOMAINS
    torch.cuda.set_per_process_memory_fraction(2.5*2**30/torch.cuda.get_device_properties(0).total_memory)
    lock=load(root/'freeze.json')
    assert lock['stage']=='frozen_before_test_fetch' and lock['scripts']==sl.inv()
    ready=load(root/'panelcache/ready.json')
    start=load(root/'panelresults/start.json')
    assert start['lock']==ready['lock']==sha(root/'freeze.json')
    assert start['ready']==sha(root/'panelcache/ready.json')
    assert ready['identity']==sha(root/'panelcache/identity.json')
    old=member(root)
    photos=[];truth=[];uids=[]
    for item in ready['items']:
        f=root/'panelcache'/('%05d'%item['i'])/'crop.npz'
        assert sha(f)==item['crop']
        with np.load(f,allow_pickle=False)as data:
            photos.append(data['x']);truth.append(data['code'])
        uids.append(item['meta']['uid'])
    assert len(uids)==len(set(uids))==480
    x=np.stack(photos);c=np.stack(truth)
    keep=c<8
    y=(c&7)>0
    assert c.shape==(480,256,256) and not (y&~keep).any()
    votes=y.astype('uint8')*32
    for j,s in enumerate(DOMAINS):
        h=lock['models']['A/'+s+'_to_cif/anchor/0']['model']
        modeldir=root/'models'
        assert sha(modeldir/'weights'/(h+'.pt'))==lock['checksums'][h]
        state=tl.get_state(modeldir,h)
        scores=scenes.get_preds(state,x,True,'cuda')
        for i,a in enumerate(scores):
            eligible=scenes.safe(a)&keep[i]
            summary=[int(v.sum())for v in (keep[i],eligible,y[i],eligible&y[i])]
            assert old[s,uids[i]]==summary,(s,i,summary,old[s,uids[i]])
            votes[i]|=eligible.astype('uint8')<<j
        print('matched all 480 historical windows',s,flush=True)
    result=[]
    for i,u in enumerate(uids):
        hist=np.bincount(votes[i][keep[i]],minlength=64).tolist()
        result.append(dict(uid=u,counts=hist))
    rec=dict(order=list(DOMAINS),freeze=start['lock'],audit=sha(root/'panelresults/teachers.json'),
             records=result)
    digest=json.dumps(rec,separators=(',',':'),sort_keys=True).encode('utf8')
    with output.open('xb')as f:f.write(digest)
    if classes is not None:
        split=[]
        for i,u in enumerate(uids):
            chosen=((c[i]&1)>0)&keep[i]
            freq=np.bincount(votes[i][chosen]-32,minlength=32)
            assert np.all(freq<=result[i]['counts'][32:])
            split.append(dict(uid=u,class2=freq.tolist()))
        with classes.open('x',encoding='utf8')as f:
            json.dump(dict(votes=sha(output),windows=split),f,separators=(',',':'),sort_keys=True)
    print('verified 2,400 marginal records, 480 histograms',sha(output),'peak MiB',torch.cuda.max_memory_allocated()/2**20)
def tables(root,output):
    votes=load(root/'screen_votes.json')
    assert votes['order']==list(DOMAINS)
    assert votes['freeze']==sha(root/'freeze.json')
    assert votes['audit']==sha(root/'panelresults/teachers.json')
    records=member(root)
    shard={v['uid']:v['shard']for v in load(root/'panelcache/identity.json')['rows'] if not v['exclude']}
    arr={v['uid']:v['counts']for v in votes['records']}
    assert len(arr)==len(votes['records'])==len(shard)==480 and set(arr)==set(shard)
    order=sorted(arr);groups=sorted(set(shard.values()))
    assert len(groups)==20
    counts=np.array([arr[u]for u in order],np.int64).reshape(480,2,32)
    assert np.min(counts)>=0
    n=counts.sum((1,2));y=counts[:,1,:].sum(1)
    assert np.all(n==65536)
    cuts=np.arange(32)
    q=np.array([k.bit_count()for k in range(32)])
    criteria={s:(cuts&(1<<j))!=0 for j,s in enumerate(DOMAINS)}
    criteria.update({'atleast'+str(k):q>=k for k in (1,2,3,4,5)})
    byphoto=np.array([[int(shard[u]==key)for u in order] for key in groups],dtype=np.float64)
    W=np.random.default_rng(9187).multinomial(20,np.full(20,1./20),size=2000)
    W=np.vstack((np.ones(20),W))
    rows=[]
    def append(key,N,Y,V,E):
        expected=V.astype('float64')*Y/N
        cols=np.column_stack([N,Y,V,E,expected,(Y>0),(E>0),((E==Y)&(Y>0))])
        if len(cols)>480:cols=cols.reshape(-1,480,8).sum(0)
        totals=W@(byphoto@cols)
        valid,crack,area,error,random,positive,touched,complete=totals.T
        assert np.min(crack)>0 and np.min(area)>0
        data=dict(rule=key,valid=int(valid[0]),positive=int(positive[0]),Y=int(crack[0]),V=int(area[0]),
                  YV=int(error[0]),any=int(touched[0]),all=int(complete[0]),draws=2000)
        for name,series in [('coverage',area/valid),('missed',error/crack),('contamination',error/area),
                            ('baseline',random/crack),('gap',(random-error)/crack),('affected',touched/positive)]:
            assert np.isfinite(series).all()
            lo,hi=np.percentile(series[1:],[2.5,97.5])
            data.update({name:float(series[0]),name+'_lo':float(lo),name+'_hi':float(hi)})
        rows.append(data)
    areas=[];overlap=[]
    for key,condition in criteria.items():
        v=counts[:,:,condition].sum((1,2))
        e=counts[:,1,condition].sum(1)
        assert np.all(e<=np.minimum(v,y))
        if key in DOMAINS:
            assert np.array_equal(np.stack([n,v,y,e],1),np.array([records[key,u]for u in order]))
            areas.append(v);overlap.append(e)
        append(key,n,y,v,e)
    append('pooled',np.tile(n,5),np.tile(y,5),np.concatenate(areas),np.concatenate(overlap))
    joint=[row for row in rows if row['rule'].startswith('atleast')]
    assert all(a['V']>=b['V'] and a['YV']>=b['YV']for a,b in zip(joint,joint[1:]))
    assert (joint[-1]['YV']>=int(np.maximum(0,np.sum(overlap,axis=0)-4*y).sum())
            and joint[-1]['YV']<=int(np.min(overlap,axis=0).sum()))
    assert rows[-1]['YV']==3904780 and rows[-1]['V']==143719232 and rows[-1]['Y']==4359525
    with output.open('x',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print('verified joint teacher table',len(rows))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['replay','tables'])
    p.add_argument('root',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--core',type=Path)
    p.add_argument('--classes',type=Path,help='also export the per-window class-2 histogram when replaying')
    a=p.parse_args()
    if not __debug__:p.error('keep assertions enabled')
    if a.action=='replay':replay(a.root.resolve(),a.output,a.core or a.root/'core',a.classes)
    else:tables(a.root,a.output)
