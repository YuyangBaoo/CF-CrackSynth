"""Collect the 15 shared real anchors and all 75 probe readouts after scoring.
Store portable relative paths only. The compact manifest contains no raw data.
"""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
from protocol_checks import fingerprint
from seal3 import D,read,save
def run(anchors,models,results,external,output):
    panel=read(external)
    out={}; hashes={}
    for s in D:
        for k in [0,1,2]:
            root=anchors/s/str(k)
            mt=read(root/'anchor.json');h=mt['sha256']
            sha=fingerprint(root/'anchor.pt')
            hashes[h]=sha
            assert s==mt['source'] and k==mt['seed']
            for t in [*D,'cif']:
                if t==s:continue
                route=s+'_to_'+t
                rec=models/'A'/route/'observer'/(str(k)+'.json')
                obs=read(rec)
                assert obs['model']==h
                cuts={}
                for arm in ['probe','anchor']:
                    if t=='cif':
                        md=panel['models'][f'A/{route}/{arm}/{k}']
                        if arm=='probe':assert md['record_hash']==fingerprint(rec)
                    else:md=read(results/'A'/route/(arm+'_'+str(k)+'.json'))
                    assert md['model']==h
                    cuts[arm]=md['cal']['threshold']
                out[f'{route}/{k}']=dict(source=s,target=t,seed=k,anchor=h,file_sha256=sha,
                    head=obs['estimate']['heads']['probe'],threshold=cuts,metadata_sha256=fingerprint(rec))
    assert len(hashes)==15 and len(out)==75
    save(output,dict(readouts=out,backbones=hashes,external_lock=fingerprint(external)))
if __name__=='__main__':run(*map(Path,sys.argv[1:6]))
