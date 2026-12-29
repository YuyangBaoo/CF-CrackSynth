"""Versioned conservative grouping. No pixel-label data are read. Keep the
official test, prefer validation to training, and quarantine the lower-priority
siblings. File-prefix grouping is precautionary, not proof of scene identity."""
from collections import defaultdict,Counter
import hashlib,io,json,numpy as np
from PIL import Image
from material import read,records,D,sid,TUT_EXCLUDE
S2={'174':'689','480':'742','539':'686','555':'710','493':'261'}
def group_id(d,key):
    if d=='s2ds_crack':k=S2.get(key,key)
    elif d=='crack500': k=key.rsplit('_',2)[0]
    elif d=='crackls315': k=key.split('-')[0]
    else:k=key
    return d+'/'+k
def build(z):
    rows=[]
    for d in D+['tut_crack']:
        for r in records(z,d):
            name=r['sample_id']
            key=r['metadata'].get('source_key',name.rsplit('/',1)[-1])
            rows.append(dict(dataset=d,uid=name,original=r['split'],role=r['split'],
                         key=key,parent=group_id(d,key),reason=''))
    owners=defaultdict(list)
    for r in rows:owners[r['parent']].append(r)
    for k,members in owners.items():
        test=any(r['original']=='test' for r in members)
        val=any(r['original']=='val' for r in members)
        for r in members:
            why=''
            if r['dataset']=='cfd' and r['key']=='042':why='label_conflict_042'
            elif r['dataset']=='tut_crack' and r['uid'].split('/')[-1] in TUT_EXCLUDE:why='rgb_similarity_screen'
            elif test and r['original']!='test':why='parent_in_test'
            elif val and r['original']=='train':why='parent_in_val'
            elif r['dataset']=='s2ds_crack' and r['key']=='493':why='same_train_as_261'
            if why:r.update(role='quarantine',reason=why)
    return rows
def fingerprint_roles(z,rows):
    refs={r['sample_id']:r for d in D+['tut_crack'] for r in records(z,d)}
    from material import dev_split
    development={r['sample_id']:s for s,v in zip(['fit','proxy','validation'],dev_split(z)) for r in v}
    out=[]
    for r in rows:
        uid=r['uid']
        with Image.open(io.BytesIO(read(z,refs[uid]['image']))) as im:
            rgb=im.convert('RGB')
            sha=hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
        out.append(dict(**r,dev=development.get(uid,''),sha256_rgb=sha))
    return out
def counts(rows):
    return {d:dict(Counter(r['role'] for r in rows if r['dataset']==d)) for d in D+['tut_crack']}
def audit_rgb(z,rows):
    # Screen near-duplicates without access to target labels or evaluation scores.
    # A short list for visual/provenance review, not a proof of originality.
    refs={r['sample_id']:r for d in D+['tut_crack'] for r in records(z,d)}
    def img(uid):return Image.open(io.BytesIO(read(z,refs[uid]['image']))).convert('RGB')
    def feat(im):
        a=np.asarray(im.convert('L').resize((24,24),Image.Resampling.BILINEAR),np.float32).ravel()
        a-=a.mean()
        return a/max(1e-6,float(np.linalg.norm(a)))
    pix=[]
    digests=defaultdict(list)
    for r in rows:
        im=img(r['uid'])
        digests[hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()].append(r['uid'])
        pix.append(feat(im))
    sim=[]
    xx=np.stack(pix)
    for i in range(0,len(xx),192):
        dot=xx[i:i+192]@xx.T
        for ia,j in zip(*np.where(dot>.95)):
            a=i+int(ia)
            if a>=j:continue
            r,s=rows[a],rows[j]
            if r['dataset']==s['dataset'] and r['dataset']!='tut_crack' and r['role']==s['role']:continue
            def rgb(uid):
                return np.asarray(img(uid).resize((256,256),Image.Resampling.BILINEAR),np.float32).ravel()
            co=float(np.corrcoef(rgb(r['uid']),rgb(s['uid']))[0,1])
            if co>.95:
                sim.append([r['uid'],s['uid'],round(float(dot[ia,j]),6),round(co,6)])
    return {'n':len(rows),'exact':[v for v in digests.values() if len(v)>1],'candidate_r095':sim}
if __name__=='__main__':
    from material import open_archive
    import argparse,csv
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument('archive')
    p.add_argument('out',type=Path)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    f,z=open_archive(a.archive)
    with f,z:
        rows=build(z)
        export=fingerprint_roles(z,rows)
        with (a.out/'roles.csv').open('x',newline='',encoding='utf-8-sig') as w:
            writer=csv.DictWriter(w,fieldnames=list(export[0]));writer.writeheader();writer.writerows(export)
        (a.out/'rgb_checks.json').write_text(json.dumps(audit_rgb(z,rows),indent=2),encoding='utf8')
        print(counts(rows))
