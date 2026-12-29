"""For SEPARATE, POST HOC teacher audits only. No GT is used to generate scores,
rank images or train models. Reconstruct foreground from the dataset raw file.
Legacy 512 full-grid and native training-grid results are distinct estimands.
"""
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np, json,io,hashlib,csv
from PIL import Image
from scipy.io import loadmat
from scipy.ndimage import binary_dilation, label
import material as m
import folds
from audit_archive import save

def hist_mask(z,path,n=512):
    with Image.open(io.BytesIO(m.read(z,path))) as a:
        return np.array(a.convert('L').resize((n,n),Image.Resampling.NEAREST))>0

def truth(z,r):
    path=r['metadata']['source_label']
    assert path.startswith('database/raw/'+r['dataset']+'/')
    b=m.read(z,path)
    other=0
    if r['dataset']=='cfd':
        s=loadmat(io.BytesIO(b),simplify_cells=True)['groundTruth']['Segmentation']
        assert set(np.unique(s)).issubset({1,2,3,4})
        # Exactly reproduce the archived == 2 rule. No assertion about IDs 3/4.
        other=int((s>2).sum())
        gt=s==2
    elif r['dataset']=='s2ds_crack':
        with Image.open(io.BytesIO(b)) as im:
            gt=(np.asarray(im.convert('RGB'))==255).all(-1)
    else:
        with Image.open(io.BytesIO(b)) as im:
            gt=np.asarray(im.convert('L'))>0
    out=np.asarray(Image.fromarray(gt.astype(np.uint8)).resize((512,512),Image.Resampling.NEAREST))>0
    stored=hist_mask(z,r['label'])
    diff=int(np.count_nonzero(stored^out))
    if diff:raise ValueError('reconstruction conflict: '+str((r['sample_id'],path,diff)))
    return out,dict(uid=r['sample_id'],file=path,raw_sha256=hashlib.sha256(b).hexdigest(),
                    pixels=int(out.sum()),native_pixels=int(gt.sum()),width=gt.shape[1],height=gt.shape[0],nonbinary_cfd_pixels=other,
                    canonical_sha256=hashlib.sha256(m.read(z,r['label'])).hexdigest(),diff=diff)

def measure(g,v,ignore=None):
    n=int(g.sum()); bad=int((g&v).sum())
    obj,total=label(g,structure=np.ones((3,3),bool))
    area=np.bincount(obj.ravel(),minlength=total+1)[1:]
    in_v=np.bincount(obj[g&v],minlength=total+1)[1:]
    keep=area>=8
    d=dict(gt=n,neg=int(v.sum()),both=bad,any=int(bad>0),
           gtpos=int(n>0),half=int(n>0 and 2*bad>=n),all=int(n>0 and bad==n),
           component_n=int(keep.sum()),component_half=int((keep&(2*in_v>=area)).sum()))
    if ignore is not None:
        assert not (ignore&v).any()
        d.update(gt_ignore=int((g&ignore).sum()),gt_unsure=int((g&~v&~ignore).sum()))
        assert d['gt_ignore']+d['gt_unsure']+d['both']==n
    return d

def compress_grid(a,n):
    return np.asarray(Image.fromarray(a.astype('uint8')).resize((n,n),Image.Resampling.NEAREST))>0

def legacy(z,out,progress=None):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    roles={r['uid']:r for r in folds.build(z)}
    ref={r['sample_id']:r for d in m.D for r in m.records(z,d)}
    paths=sorted(p[len(m.P):] for p in z.namelist() if p.startswith(m.P+'supplement_results_v6/pilot/pairs/') and p.endswith('/manifest.jsonl'))
    logs=[]; raw={}; entries=[]; scores=[]
    for path in paths:
        s,t=path.split('/')[-2].split('_to_')
        if s not in m.D or t not in m.D or s==t:continue
        rows=[json.loads(l) for l in m.read(z,path).decode('utf-8-sig').splitlines() if l.strip()]
        by=defaultdict(list)
        for row in rows:by[row['background_sample_id']].append(row)
        for uid,rr in sorted(by.items()):
            r=ref[uid]
            assert r['split']=='train' and r['dataset']==t
            eg=rr[0]
            g,info=truth(z,r)
            raw[uid]=info
            v=hist_mask(z,eg['valid_mask'])
            ig=hist_mask(z,eg['ignore_mask'])
            with Image.open(io.BytesIO(m.read(z,eg['negative_image']))) as im:
                assert np.array_equal(m.load(z,r,side=512),np.asarray(im.convert('RGB')))
            old=roles[uid]
            grid=512 if t in ('crack500','cfd') else 256
            key=dict(source=s,target=t,uid=uid,parent=old['parent'],kept=int(old['role']=='train'),n_pairs=len(rr))
            rec={**key,**measure(g,v,ig)}
            scores.append(rec)
            gg=compress_grid(g,grid);vv=compress_grid(v,grid);ii=compress_grid(ig,grid)
            entries.append({**key,'side':grid,**measure(gg,vv,ii)})
            rc=hashlib.sha256(m.read(z,eg['valid_mask'])).digest()
            for x in rr:
                meta=x['metadata']
                assert meta['surface_mode']=='full' and meta['valid_threshold']==.05 and meta['ignore_threshold']==.10
                assert '/'+s+'/csf50k_full40k/seed0/' in meta['teacher_checkpoint']
                assert hashlib.sha256(m.read(z,x['valid_mask'])).digest()==rc
                c=hist_mask(z,x['label'])
                a=hist_mask(z,x['support_mask'])
                assert not (c&~a).any() and not (a&~v).any()
                logs.append(dict(source=s,target=t,id=x['sample_id'],uid=uid,core=int(c.sum()),
                        core_gt=int((c&g).sum()),support=int(a.sum()),support_gt=int((a&g).sum()),
                        outside_gt=int((g&v&~a).sum()),v_gt=rec['both']))
            if progress is not None:progress.update(source=s,target=t,images=len(raw),contexts=len(scores),pairs=len(logs))
    assert len(raw)==500 and len(scores)==1070 and sum(x['both'] for x in scores)==2150979
    assert len(logs)==sum(x['n_pairs'] for x in scores)
    save(out,'raw_labels.csv',list(raw.values()))
    save(out,'screen512.csv',scores)
    save(out,'training_grid.csv',entries)
    save(out,'insertions.csv',logs)
    return scores,entries,logs,list(raw.values())

def verify_out_of_pool(z,out,progress=None,device='cuda',branch='real_only'):
    """An additional historical screen audit. Use ALL kept old validation
    RGB records before mining. Stored test labels are never opened. A fixed
    40k anchor may have seen related CSF geometry. No claim of external validity.
    """
    import torch
    import torch.nn.functional as F
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    role={r['uid']:r for r in folds.build(z)}
    audit=[]; raw={}; records=[]
    for t in m.D:
        ref=[r for r in m.records(z,t) if role[r['sample_id']]['role']=='val']
        assert all(r['split']=='val' for r in ref)
        x=m.arr(z,ref)
        # Complete screening for every source using only unlabelled RGB.
        screens={}
        for s in m.D:
            if s==t:continue
            state,meta=m.checkpoint(z,s,branch,0)
            net=m.model()
            net.load_state_dict(state,strict=True)
            net.to(device).eval()
            p=m.predict(net,x,batch=8,flip=True)
            del net,state
            for r,a in zip(ref,p):
                prob=F.interpolate(torch.as_tensor(a)[None,None],(512,512),mode='bilinear',align_corners=False)[0,0].numpy()
                ig=binary_dilation(prob>=.10,iterations=5)
                v=(prob<=.05)&~ig
                screens[s,r['sample_id']]=(np.packbits(v),np.packbits(ig),meta['sha256'])
        for r in ref:
            uid=r['sample_id']
            g,raw[uid]=truth(z,r)
            for s in m.D:
                if s==t:continue
                v,ig,h=screens[s,uid]
                masks=[np.unpackbits(q).reshape(g.shape).astype(bool) for q in (v,ig)]
                audit.append(dict(branch=branch,source=s,target=t,uid=uid,parent=role[uid]['parent'],
                                  teacher_sha256=h,**measure(g,*masks)))
        if progress is not None:progress.update(target=t,images=len(raw),contexts=len(audit))
    save(out,'raw_validation.csv',list(raw.values()))
    save(out,'independent_screen.csv',audit)
    return audit,list(raw.values())

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('task',choices=('legacy','validation','validation_csf'))
    p.add_argument('archive');p.add_argument('out',type=Path)
    args=p.parse_args()
    f,z=m.open_archive(args.archive)
    with f,z:
        output=legacy(z,args.out) if args.task=='legacy' else verify_out_of_pool(z,args.out,branch='real_only' if args.task=='validation' else 'csf50k_full40k')
        print([len(a) for a in output])
