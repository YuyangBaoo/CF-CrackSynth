"""Frozen U-MiT segmentor. Recheck all original aggregate counts before
stratifying by actual CSF mask recurrence. Does not retrain, recalibrate or
require any historical destination examples. No estimation of a causal effect."""
import sys,json
from pathlib import Path
from csf_rgb import table,write,sha,np
def replay(history,weight,ref,out,*catalog):
    import material as m,anchors
    try:
        import reference_umit_fixed as um
    except ImportError:
        import reference_umit as um
    record=json.loads((ref/'calibration.json').read_text())
    old=json.loads((ref/'csf_check.json').read_text())
    assert sha(Path(um.__file__).read_bytes())==record['script']
    anchors.setup(0);net=um.read_model(weight)
    if catalog:
        from portable import Directory
        class Tree(Directory):
            def read(self,k):
                path=Path(k)
                assert path.parent.parent.name=='testing' and path.parent.name in ('images','masks') and path.suffix=='.png'
                return self.root.joinpath(*path.parts[-3:]).read_bytes()
        z=Tree(history)
        r=um.order(table(catalog[0]/'CSF-validation-test.csv'),'test')
        x,y=m.arr(z,r,need_mask=True)
    else:
        part,z=m.open_archive(history)
        with part,z:
            r=um.order(m.records(z,'csf50k_full'),'test')
            x,y=m.arr(z,r,need_mask=True)
    assert old['ids']==m.sid('\n'.join(v['sample_id'] for v in r))
    print(len(r),'test images',flush=True)
    p=um.predict(net,x,record['normalization'])
    rows=[]
    for tag,t in [('half',.5),('selected',record['threshold'])]:
        v=um.volume(y,p,t)
        assert v==old[tag],(v,old[tag])
        print(tag,'all counts identical',flush=True)
        pred=p>=t
        for im,mask,a,b in zip(r,y,pred,x,strict=True):
            rows.append(dict(uid=im['sample_id'],tag=tag,threshold=t,
                 truth=int(mask.sum()),pred=int(a.sum()),tp=int((mask&a).sum()),
                 direct=sha(np.packbits(mask,axis=1).tobytes()),rgb=sha(b.tobytes())))
    write(out/'umit_rows.csv',rows)
def summary(src,ref,out):
    from csf_rgb import merged
    idx={r['uid']:r for r in merged(src) if r['split']=='test'}
    flags={r['uid']:{k:int(v) for k,v in r.items() if k!='uid'} for r in table(out/'overlap_flags.csv')}
    rows=table(src/'umit_rows.csv')
    old=json.loads((ref/'csf_check.json').read_text())
    assert set(idx)==set(flags) and len(idx)==5000 and len(rows)==10000
    blocks=[]
    for tag in ('half','selected'):
        v=[r for r in rows if r['tag']==tag]
        assert len(v)==len(set(r['uid'] for r in v))==5000
        for r in v:
            a=idx[r['uid']]
            assert int(r['truth'])==int(a['positive']) and all(r[k]==a[k] for k in ('direct','rgb'))
        t=float(v[0]['threshold'])
        for criterion in ('all','direct_train','no_direct_train','either_direct','neither_direct','neither_orbit','neither_orbit_distinct','train_pair','no_train_pair'):
            sel=[]
            for i,r in enumerate(v):
                f=flags[r['uid']]
                yes=f['direct_train'];a=yes or f['direct_val'];b=f['orbit_train'] or f['orbit_val']
                ok={'all':1,'direct_train':yes,'no_direct_train':not yes,'either_direct':a,
                   'neither_direct':not a,'neither_orbit':not b,'neither_orbit_distinct':not b,
                   'train_pair':f['pair_train'],'no_train_pair':not f['pair_train']}[criterion]
                if ok:sel.append(i)
            if not sel:continue
            if criterion=='neither_orbit_distinct':
                # Use lowest test ID for each D4 orbit not represented in train or validation.
                unique={}
                for i in sorted(sel,key=lambda i:v[i]['uid'],reverse=True):unique[idx[v[i]['uid']]['orbit']]=i
                sel=sorted(unique.values())
            g,k,h=map(lambda j:np.array([int(v[i][j]) for i in sel]),['truth','pred','tp'])
            G,K,H=int(g.sum()),int(k.sum()),int(h.sum())
            data=dict(threshold=t,tp=H,pred=K,ref=G,miou_binary_global=H/(G+K-H),dice_global=2*H/(G+K),
                      image_iou=float(np.mean(h/(g+k-h))),image_dice=float(np.mean(2*h/(g+k))))
            if criterion=='all':assert data==old[tag]
            blocks.append(dict(tag=tag,criterion=criterion,n=len(sel),**data))
    write(out/'strata.csv',blocks)
if __name__=='__main__':
    assert __debug__
    (replay if sys.argv[1]=='replay' else summary)(*map(Path,sys.argv[2:]))
