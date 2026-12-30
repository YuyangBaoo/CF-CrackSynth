"""Verify reported figure cases, score tensors and accepted input records without the provider's images."""
from pathlib import Path
import numpy as np,hashlib,json,sys,csv
from choose_cases import choose,METHODS
from workload_cases import select
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(f):
    with f.open(encoding='utf-8-sig',newline='')as t:return list(csv.DictReader(t))
def sha(b):return hashlib.sha256(b).hexdigest()
def verify_banks(base):
    rec=rows(HERE/'data/external_pairs.csv')
    actual=read(HERE/'data/external_replay.json')
    assert len(rec)==len(actual)==640
    assert read(HERE/'data/external_pilot.json')==[actual[49]]
    original={r['uid']:r for r in rows(base/'catalog/CPENG9187-INDEX.csv')}
    known={}
    with np.load(HERE/'data/external_masks.npz',allow_pickle=False)as f:
        assert f.files==['placement']
        a=f['placement']
    assert a.dtype==np.uint8 and a.shape==(640,256,32)
    for index,(r,d)in enumerate(zip(rec,actual,strict=True)):
        bank=r['bank'];part,src=bank.split('/')
        assert r['number']==str(index%64+1)
        if bank not in known:
            directory,target=(base,'cif')if part=='C'else(base/'deep','deepcrack')
            z=read(directory/'models/A'/(src+'_to_'+target)/'rank.json')
            accepted=[v for v in z['draws']if v['status']=='accepted']
            assert len(accepted)==64 and z['digest']==sha(('\n'.join(q['fingerprint']for q in accepted)+'\n').encode())
            known[bank]=accepted
        observed=known[bank][index%64]
        assert (str(observed['draw']),str(observed['seed']),observed['bg'],observed['source'],observed['fingerprint'])==tuple(r[k]for k in ['draw','seed','background_id','source_id','fingerprint'])
        assert d==dict(bank=bank,number=r['number'],digest=r['fingerprint'])
        assert int(r['v_index'])==index and sha(a[index].tobytes())==r['v_sha256']
        k=original[r['source_id']]
        assert (k['dataset'],k['role'],k['raw_mask_sha'],k['binary'])==(src,'train',r['mask_sha256'],r['binary_sha256'])
        assert len(r['image_sha256'])==len(r['grid_sha256'])==64
    assert len(known)==10
    print('Matched 640 fingerprints, acceptance positions, donors and eligibility arrays across 10 banks.')
def verify_cases(base):
    cases=choose(base)
    assert cases==read(HERE/'data/cases.json')and select()==read(HERE/'data/workload_cases.json')
    checks=read(HERE/'data/case_check.json')
    crops=read(HERE/'data/regions.json')
    port=read(HERE/'data/portability.json')
    assert len(port)==12 and len(cases)==len(checks)==len(crops)==4
    total=0
    with np.load(HERE/'data/screen.npz',allow_pickle=False)as z:
        keys=z['ids'];active=np.unpackbits(z['eligibility'],axis=-1)
        assert active.shape==(5,480,256,256)
    teachers=read(base/'panelresults/teachers.json')
    assert len(teachers)==2400
    for j,item in enumerate(teachers):
        assert keys[j%480]==item['uid']
        if item['valid']==65536:assert item['V']==int(active[j//480,j%480].sum())
    first=teachers[:480]
    eligible=[i for i,r in enumerate(first)if r['valid']==65536 and 1000<=r['Y']<16384]
    choice=min(eligible,key=lambda i:(abs(first[i]['YV']/first[i]['Y']-.5),first[i]['uid']))
    teacher=read(HERE/'data/teacher_case.json')
    assert teacher['record']==teachers[choice]and choice==teacher['index']and len(eligible)==28
    for item,conf,crop in zip(cases,checks,crops,strict=True):
        i=item['zero_index']
        assert item['uid']==conf['uid']==crop['uid']==keys[i]
        assert item['t']==.1 and crop['window']['height']==crop['window']['width']==608
        tp=item['tp'];fp=item['fp']
        assert conf['after_pairing_added']-conf['after_pairing_removed']==tp[2]+fp[2]-tp[1]-fp[1]
        for arm,t in zip(METHODS,['Hard','Insert','Paired'],strict=True):
            [machine]=[k for k in port if k['uid']==item['uid']and k['arm']==t]
            file=HERE/'tiles'/('cracktree260_0_'+arm+'_%03d.npz'%i)
            with np.load(file,allow_pickle=False)as z:
                assert z.files==['scoretiles']
                vals=z['scoretiles']
            assert vals.dtype==np.float32 and vals.shape[1:]==(256,256) and vals.min()>=0 and vals.max()<=1
            assert machine['reference_score_sha256']==sha(vals.tobytes())==conf['sha256'][arm]
            total+=len(vals)
    assert sum(x['mask_disagreements']for x in port)==530
    assert sum(x['positions']for x in port)==194088960
    print('Verified original scores for',total,'tiles, four case selections, one audit example and two workload examples.')
def verify(base):
    verify_banks(base)
    verify_cases(base)
if __name__=='__main__':
    assert __debug__
    verify(Path(sys.argv[1]))
