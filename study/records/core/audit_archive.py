"""Read only the user-specified CF-CrackGuard archive. Python 3.10+, NumPy, Pillow.
No weight unpickling, remote calls, GPU, or model selection. Writes to a new folder.
Run OFFLINE for the historical audit. Do not expose this data to new model selection.
"""
import argparse, bisect, collections, csv, hashlib, io, itertools, json, random, zipfile
from pathlib import Path
import numpy as np
from PIL import Image

class Parts(io.RawIOBase):
    def __init__(self, paths):
        super().__init__()
        self.parts=[p.open('rb') for p in paths]
        self.cut=[0]+list(itertools.accumulate(p.stat().st_size for p in paths))
        self.pos=0
    def tell(self): return self.pos
    def seekable(self): return True
    def readable(self): return True
    def seek(self, offset, whence=0):
        target=[0, self.pos, self.cut[-1]][whence]+offset
        if target<0: raise OSError('negative seek')
        self.pos=target
        return target
    def read(self,n=-1):
        n=self.cut[-1]-self.pos if n<0 else min(n,self.cut[-1]-self.pos)
        chunks=[]
        while n>0:
            i=bisect.bisect_right(self.cut,self.pos)-1
            f=self.parts[i]
            f.seek(self.pos-self.cut[i])
            x=f.read(min(n,self.cut[i+1]-self.pos))
            if not x: raise OSError('truncated archive')
            chunks.append(x)
            self.pos+=len(x)
            n-=len(x)
        return b''.join(chunks)
    def close(self):
        for f in self.parts: f.close()
        super().close()

def open_parts(p):
    p=Path(p)
    if p.is_dir():
        parts=sorted(p.glob('CF-CrackGuard.zip.[0-9][0-9][0-9]'))
        if not parts or [int(f.suffix[1:]) for f in parts]!=list(range(1,len(parts)+1)):
            raise ValueError('expected consecutive CF-CrackGuard.zip.001 etc.')
    else: parts=[p]
    return Parts(parts)

def save(folder,name,rows):
    if not rows: raise ValueError('empty output '+name)
    with (folder/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run(z,out):
    pre='cf-cracksynth/'
    def data(path): return z.read(pre+path)
    def lines(path): return [json.loads(line) for line in data(path).decode('utf-8-sig').splitlines() if line.strip()]
    def man(name): return lines('database/canonical/manifests/'+name+'.jsonl')
    def im(p): return Image.open(io.BytesIO(data(p)))
    def mask(p,n=512):
        return np.asarray(im(p).convert('L').resize((n,n),Image.Resampling.NEAREST))>0
    # The 743 original S2DS records retain all classes. Use the raw RGB mask.
    D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
    canon={k:{r['sample_id']:r for r in man(k)} for k in D}
    sets={k:{r['sample_id'] for r in man('s2ds_crack'+k)} for k in ['_nonempty','_crackonly']}
    srows=[]
    for uid,r in canon['s2ds_crack'].items():
        pal=im(r['metadata']['source_label']).convert('RGB').getcolors(10000)
        assert pal is not None
        colors=sorted(c for count,c in pal if c!=(0,0,0))
        present=(255,255,255) in colors
        only=colors==[(255,255,255)]
        assert present==(uid in sets['_nonempty']) and only==(uid in sets['_crackonly'])
        srows.append(dict(split=r['split'],id=uid,source_key=r['metadata']['source_key'],
                      all232=int(present),paper188=int(only),canonical_pixels=int(mask(r['label']).sum()),
                      raw_colors=';'.join(map(str,colors))))
    assert len(srows)==743 and sum(r['all232']-r['paper188'] for r in srows)==44
    save(out,'s2ds.csv',srows)
    # Do not treat a repeated background as a new independent observation.
    # A different source can generate a different teacher mask for the same image.
    paths=sorted(p[len(pre):] for p in z.namelist() if p.startswith(pre+'supplement_results_v6/pilot/pairs/')
                 and p.endswith('/manifest.jsonl'))
    assert len(paths)==30
    neg,resize,rdduids=[],[],set()
    pair_count=0
    for path in paths:
        source,target=path.split('/')[-2].split('_to_')
        records=lines(path)
        pair_count+=len(records)
        if target=='rdd2022_field':
            rdduids.update(r['background_sample_id'] for r in records)
            continue
        if target==source: continue
        bybg=collections.defaultdict(list)
        for r in records: bybg[r['background_sample_id']].append(r)
        for uid,rr in bybg.items():
            ref=canon[target][uid]
            assert ref['split']=='train'
            assert len({z.getinfo(pre+r['valid_mask']).CRC for r in rr})==1
            r=rr[0]
            original=im(ref['image']).convert('RGB').resize((512,512),Image.Resampling.BILINEAR)
            assert original.tobytes()==im(r['negative_image']).convert('RGB').tobytes()
            for size in sorted({512,512 if target in ('crack500','cfd') else 256}):
                gt=mask(ref['label'],size)
                v=mask(r['valid_mask'],size)
                neg.append(dict(source=source,target=target,background_id=uid,n_pairs=len(rr),px=size,
                                valid=int(v.sum()),gt=int(gt.sum()),both=int((v & gt).sum())))
        if target in ['cracktree260','crackls315','s2ds_crack']:
            for r in records:
                a=im(r['image']).convert('RGB')
                b=im(r['negative_image']).convert('RGB')
                v=mask(r['valid_mask'],256)
                m=mask(r['support_mask'],256)
                m0=mask(r['support_mask'])
                changed=np.any(np.asarray(a)!=np.asarray(b),axis=-1)
                q,q0=[np.asarray(obj.resize((256,256),Image.Resampling.BILINEAR)).astype(int) for obj in (a,b)]
                diff=np.abs(q-q0).max(axis=-1)
                resize.append(dict(s=source,t=target,pair=r['sample_id'],outside_orig=int((changed&~m0).sum()),
                                   outside=int(((diff>0)&~m).sum()),outside_valid=int(((diff>0)&~m&v).sum()),
                                   above1=int(((diff>1)&~m&v).sum()),maximum=int(diff[(~m)&v].max())))
    base=[r for r in neg if r['px']==512]
    assert pair_count==9760 and len(base)==1070 and len(resize)==640
    assert len({r['background_id'] for r in base})==500
    assert sum(r['both'] for r in base)==2150979 and sum(r['both']>0 for r in base)==747
    save(out,'negative_masks_by_grid.csv',neg)
    save(out,'outside_after_resizing.csv',resize)
    rdd=man('rdd2022_field')
    seq=sorted(rdd,key=lambda r:r['metadata']['source_annotation'])
    random.Random(20260709).shuffle(seq)
    assert [r['sample_id'] for r in rdd]==[r['sample_id'] for r in seq]
    n=len(rdd)
    n_eval,n_cal=round(n*.50),round(n*.10)
    assert [r['split'] for r in rdd]==['eval']*n_eval+['hard_calib']*n_cal+['adapt_train']*(n-n_eval-n_cal)
    assert rdduids <= {r['sample_id'] for r in rdd if r['split']=='adapt_train'}
    groups=collections.defaultdict(list)
    for r in rdd:
        info=z.getinfo(pre+r['image'])
        groups[(info.file_size,info.CRC)].append(r)
    dup=[]
    for group in groups.values():
        if len({r['split'] for r in group})<=1: continue
        digest=[hashlib.sha256(data(r['image'])).hexdigest() for r in group]
        for r,h in zip(group,digest):
            if digest.count(h)>1: dup.append(dict(id=r['sample_id'],role=r['split'],sha256=h))
    if dup:save(out,'rdd_exact_duplicates.csv',dup)
    evaluation=[r for r in rdd if r['split']=='eval']
    counts=collections.Counter(b['class'] for r in evaluation for b in r['boxes'])
    classes_info={'check':hashlib.sha256('|'.join(r['sample_id'] for r in evaluation).encode()).hexdigest(),
                  'counts':[[sum(b['class']==key for b in r['boxes']) for key in ['D00','D10','D20']] for r in evaluation]}
    (out/'rdd_class_counts.json').write_text(json.dumps(classes_info),encoding='utf-8')
    summary=dict(all_pairs=pair_count,route_backgrounds=len(base),unique_backgrounds=len({r['background_id'] for r in base}),
                 overlaps=sum(r['both']>0 for r in base),at_least_half=sum(2*r['both']>=r['gt']>0 for r in base),
                 pixels={k:sum(r[k] for r in base) for k in ['gt','valid','both']},
                 resize_affected=sum(r['outside_valid']>0 for r in resize),
                 rdd_role_counts=dict(collections.Counter(r['split'] for r in rdd)),rdd_eval_box_counts=dict(counts))
    (out/'audit.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('archive',help='folder containing .001 etc. OR single joined ZIP')
    ap.add_argument('output',type=Path,help='new local results folder')
    args=ap.parse_args()
    with open_parts(args.archive) as file, zipfile.ZipFile(file) as z:
        args.output.mkdir(parents=True,exist_ok=False)
        run(z,args.output)
