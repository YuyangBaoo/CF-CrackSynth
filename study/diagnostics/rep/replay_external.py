"""Rebuild a training pair from one original mask and one external image.
The only stored image-shaped component is the teacher's eligibility mask.
No model, network access or GPU is needed for inspect or replay.
"""
from pathlib import Path
import sys,argparse,json,io,csv,hashlib
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
SOURCES=('cracktree260','crack500','crackls315','cfd','s2ds_crack')
def sha(b):return hashlib.sha256(b).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def setup(root):
    global np,Image,ImageOps,cf,rp
    sys.path[:0]=[str(root),str(root/'core'),str(root/'studyA'/'core')]
    import numpy as np
    from PIL import Image,ImageOps
    import cif_full as cf,replay_pairs as rp
    rp.libraries()
def metadata(root):
    originals={r['uid']:r for r in rows(root/'catalog/CPENG9187-INDEX.csv')}
    cif={r['uid']:r for r in read(root/'cif_rgb/rgb.json')}
    deep={r['uid']:r for r in read(root/'deep/train_manifest.json')['records']if not r['exclude']}
    with np.load(root/'deep/train_rgb.npz',allow_pickle=False)as d:
        buffers={k:v for k,v in zip(d['ids'].tolist(),d['rgb'],strict=True)}
    packed=[];records=[];arrays={}
    for key,target,src in [('C','cif',root),('D','deepcrack',root/'deep')]:
        for s in SOURCES:
            bank=key+'/'+s
            folder=src/'models/A'/(s+'_to_'+target)
            plan=read(folder/'rank.json')
            accepted=[r for r in plan['draws']if r['status']=='accepted']
            with np.load(folder/'rank.npz',allow_pickle=False)as d:
                assert len(accepted)==64 and [q['bg']for q in accepted]==d['bgid'].tolist()
                masks=d['placement']
            for j,(rec,mask)in enumerate(zip(accepted,masks,strict=True)):
                uid=rec['bg'];m=originals[rec['source']]
                assert m['role']=='train' and m['dataset']==s
                if key=='C':
                    r=cif[uid];f=root/'cif_rgb'/r['rgb']
                    assert sha(f.read_bytes())==r['rgb_hash']
                    a=np.load(f,allow_pickle=False)
                    hw=(r['width'],r['height'])
                    path=r['shard']+'.parquet'
                    rule=r['orientation_rule'];pix=r['pixel_sha256']
                else:
                    r=deep[uid];a=buffers[uid];hw=tuple(r['size'])
                    path=r['source'];rule='raw_dimensions';pix=r['image_sha256']
                    assert sha(a.tobytes())==r['grid_sha256']
                assert a.dtype==np.uint8 and a.shape==(256,256,3)
                arrays[uid]=a
                records.append(dict(bank=bank,number=str(j+1),draw=rec['draw'],seed=rec['seed'],fingerprint=rec['fingerprint'],
                    background_id=uid,image=path,image_sha256=r['file_sha256'],orientation=rule,w=hw[0],h=hw[1],
                    pixel_sha256=pix,grid_sha256=sha(a.tobytes()),source_id=m['uid'],mask=m['source_label'],
                    mask_sha256=m['raw_mask_sha'],mw=m['w'],mh=m['h'],binary_sha256=m['binary'],
                    v_index=len(packed),v_sha256=sha(mask.tobytes())))
                packed.append(mask)
    assert len(records)==640 and np.stack(packed).shape==(640,256,32)
    return records,np.stack(packed),arrays
def regenerate_all(root,raw,report,pilot):
    setup(root)
    rec,packed,arrays=metadata(root)
    class Replay(rp.Originals):
        def rgb(self,uid):return arrays[uid]
    ds=Replay(raw=raw)
    ds.inventory(rec)
    results=[]
    for j,r in enumerate(rec):
        if pilot and not (r['bank']=='C/cracktree260'and r['number']=='50'):continue
        item=rp.regenerate(r,packed,ds)
        results.append(dict(bank=r['bank'],number=r['number'],digest=rp.digest(item)))
        if (j+1)%64==0:print(r['bank'],len(results),flush=True)
    DATA.mkdir(exist_ok=True)
    if not pilot:
        first=read(DATA/'external_pilot.json')
        assert len(first)==1 and first[0]==results[49]
        with (DATA/'external_pairs.csv').open('w',encoding='utf8',newline='')as f:
            w=csv.DictWriter(f,fieldnames=list(rec[0]),lineterminator='\n');w.writeheader();w.writerows(rec)
        np.savez_compressed(DATA/'external_masks.npz',placement=packed)
    report.write_text(json.dumps(results,indent=1,sort_keys=True)+'\n',encoding='utf8')
    print('verified',len(results),'pairs',flush=True)
def get_image(r,f):
    if f.suffix.lower()=='.parquet':
        assert r['bank'].startswith('C/')
        import duckdb
        with duckdb.connect(':memory:')as cn:
            cn.execute('SET threads=1')
            [(b,)]=cn.execute('SELECT image.bytes FROM read_parquet(?) WHERE image_id=?',[str(f),int(r['background_id'].split('/')[1])]).fetchall()
    else:b=f.read_bytes()
    assert sha(b)==r['image_sha256']
    with Image.open(io.BytesIO(b))as o:
        if r['orientation']=='display':o=ImageOps.exif_transpose(o)
        img=o.convert('RGB')
    assert img.size==(int(r['w']),int(r['h']))
    assert sha(str(img.size).encode()+img.tobytes())==r['pixel_sha256']
    if r['bank'].startswith('C/'):x,_=cf.adaptation_crop(np.array(img),r['background_id'])
    else:x=np.asarray(img.resize((256,256),Image.Resampling.BILINEAR))
    assert sha(x.tobytes())==r['grid_sha256']
    return x
def replay(root,row,image,mask,out=None):
    setup(root)
    class Replay(rp.Originals):
        def rgb(self,uid):
            assert uid==row['background_id']
            return get_image(row,image)
    d=Replay(mask=mask);d.inventory([row])
    with np.load(DATA/'external_masks.npz',allow_pickle=False)as fp:
        item=rp.regenerate(row,fp['placement'],d)
    if out:rp.save(out,row,item)
    print('verified',row['bank'],row['number'],rp.digest(item),flush=True)
    return item
def pick(bank,i):
    [row]=[r for r in rows(DATA/'external_pairs.csv')if r['bank']==bank and int(r['number'])==i]
    return row
def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(required=True,dest='cmd')
    for k in ['inspect','replay']:
        a=sub.add_parser(k)
        a.add_argument('--bank',default='C/cracktree260')
        a.add_argument('--number',type=int,default=50,choices=range(1,65))
        if k=='replay':
            for n in ('records','image','mask','out'):a.add_argument('--'+n,type=Path,required=True)
    a=sub.add_parser('build-index')
    a.add_argument('root',type=Path);a.add_argument('raw',type=Path);a.add_argument('--pilot',action='store_true')
    args=p.parse_args()
    if args.cmd=='build-index':
        regenerate_all(args.root,args.raw,DATA/('external_pilot.json'if args.pilot else'external_replay.json'),args.pilot)
    else:
        r=pick(args.bank,args.number)
        if args.cmd=='inspect':print(json.dumps(r,indent=2))
        else:replay(args.records,r,args.image,args.mask,args.out)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions')
    main()
