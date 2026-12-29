"""Verify two optional state bundles without deserializing their tensors.
For the fitted real anchors, also compare the tensor digests to readouts.json.
Use --install to expand validated files into an empty location. The path
following --install is a new directory, with A/ or cf-cracksynth/ as its child.
"""
import argparse,hashlib,json,zipfile,sys,itertools,math,os,stat,shutil
from pathlib import Path,PurePosixPath
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
N=[182,1860,127,81,558]
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def sha_file(fp):
    h=hashlib.sha256()
    for b in iter(lambda:fp.read(1048576),b''):h.update(b)
    return h.hexdigest()
def digest(f):
    with open(f,'rb') as fp:return sha_file(fp)
def names(a):
    inputs={}
    all_files=a.infolist()
    if len(set(i.filename for i in all_files))!=len(all_files):raise ValueError('repeated name')
    for i in all_files:
        u=PurePosixPath(i.filename)
        if i.is_dir() or u.is_absolute() or u.as_posix()!=i.filename or '..' in u.parts or '\\' in i.filename or ':' in i.filename:
            raise ValueError('non-standard name')
        if i.file_size>96*1024**2 or stat.S_ISLNK(i.external_attr>>16):
            raise ValueError('size or type')
        with a.open(i) as fp:inputs[i.filename]=sha_file(fp)
    return inputs
def inventory(f,branch,observed=None,portable=None):
    h=digest(f)
    states={}
    with zipfile.ZipFile(f) as a:
        entries=names(a)
        if branch=='A':
            expected=set()
            for s,k in itertools.product(D,range(3)):
                key=s+'/'+str(k);root='A/'+key+'/anchor'
                w=root+'.pt';p=root+'.json';expected.update([w,p])
                v=json.loads(a.read(p));n=N[D.index(s)]
                assert v['source']==s and v['seed']==k and v['N']==n and v['batch']==16
                assert v['epochs']==len(v['loss'])==120 and v['steps']==math.ceil(n/16)*120
                assert all(math.isfinite(l) for l in v['loss']) and len(v['sha256'])==64
                states[key]=dict(model=v['sha256'],file=entries[w],n=n,epochs=120,steps=v['steps'],fit_digest=v['fit_digest'])
            if observed:
                seen=read(observed)['readouts'];assert len(seen)==75
                for val in seen.values():
                    info=states[val['source']+'/'+str(val['seed'])]
                    assert info['model']==val['anchor'] and info['file']==val['file_sha256']
        else:
            if portable is None:raise ValueError('give --portable portable_check.json for B')
            cf=read(portable)['csf'];expected={r['member'] for r in cf}
            for r in cf:
                key=r['source']+'/'+str(r['seed'])
                raw=entries[r['member']];assert raw==r['digest']
                states[key]=dict(model=r['state'],file=raw)
        assert set(entries)==expected and len(states)==len({v['model'] for v in states.values()})==15
    return dict(bundle=branch,sha256=h,size=f.stat().st_size,files=entries,states=states)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('branch',choices=['A','B']);p.add_argument('zipfile',type=Path)
    p.add_argument('--manifest',type=Path);p.add_argument('--record',type=Path)
    p.add_argument('--observed',type=Path);p.add_argument('--portable',type=Path)
    p.add_argument('--install',type=Path);a=p.parse_args()
    if not __debug__:raise RuntimeError('Do not disable checks.')
    inv=inventory(a.zipfile,a.branch,a.observed,a.portable)
    if a.manifest and read(a.manifest)!=inv:raise ValueError('unexpected content')
    if a.record:
        with a.record.open('x',encoding='utf8') as f:json.dump(inv,f,indent=1,sort_keys=True)
    print('passed',a.branch,'states',len(inv['states']),'bytes',inv['size'],'sha256',inv['sha256'])
    if a.install:
        if not a.manifest:raise ValueError('use --manifest to verify file integrity')
        a.install.mkdir(exist_ok=False,parents=True)
        with zipfile.ZipFile(a.zipfile) as z:
            for k,v in inv['files'].items():
                out=a.install/k;out.parent.mkdir(parents=True,exist_ok=True)
                with z.open(k) as src,out.open('xb') as dst:shutil.copyfileobj(src,dst)
                if digest(out)!=v:raise ValueError('copy verification failed')
        print('installed in',a.install)
if __name__=='__main__':main()
