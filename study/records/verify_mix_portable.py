"""Private end-to-end check of the portable CSF import with the exact source pairs.
This check uses the archived byte stream only to simulate a contributor supplying
the official training files. Only the input counts and digests are retained.
"""
from pathlib import Path
import tempfile,sys,shutil,time,hashlib,json,os
import mix_import as imp
import material as m
def test(root,archive,portable,mix):
    t=time.monotonic()
    assert os.path.samefile(root,imp.HERE)
    plan=imp.read(mix/'plan.json')
    assert plan['ids']==imp.read(root/'mix/plan.json')['ids']
    pairs=imp.inventory(root)
    assert len(pairs)==8000
    with tempfile.TemporaryDirectory(prefix='check-matched-',dir=root) as temp:
        temp=Path(temp)
        target=temp/'build'
        db=Path('cf-cracksynth/database')
        for file in [Path('CPENG9187.portable.json'),db/'canonical/manifests/csf50k_full.jsonl']:
            p=target/file;p.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(portable/file,p)
        folder=db/'raw/csf50k/CSF-50K/training'
        shutil.copytree(portable/folder,target/folder)
        raw=temp/'pool'
        same=different=0
        stream,z=m.open_archive(archive)
        with stream,z:
            for i,(rel,h) in enumerate(pairs):
                saved=target/'cf-cracksynth'/rel
                if saved.is_file():
                    if imp.sha(saved)==h:same+=1
                    else:different+=1
                path=raw.joinpath(*rel.parts[-3:]);path.parent.mkdir(parents=True,exist_ok=True)
                data=m.read(z,rel.as_posix())
                assert hashlib.sha256(data).hexdigest()==h
                path.write_bytes(data)
                if (1+i)%2000==0:print('raw',1+i,'time',round(time.monotonic()-t,1),flush=True)
        # The intermediate folder now has files on exactly the documented layout.
        imp.stage(target,raw)
        stats={}
        stream,z=m.open_archive(target)
        with stream,z:
            d={r['sample_id']:r for r in m.records(z,'csf50k_full')}
            xx,yy=m.arr(z,[d[v] for v in plan['ids']],need_mask=True)
            assert len(xx)==len(yy)==4000
            stats=dict(rgb=hashlib.sha256(xx.tobytes()).hexdigest(),masks=hashlib.sha256(yy.tobytes()).hexdigest(),
                           positives=int(yy.sum()),plan=imp.sha(mix/'plan.json'))
            assert stats==imp.read(mix/'pairs.json')
        imp.stage(target,raw)
        assert (same+different)%2==0
        tested=dict(check='deterministic 4000-pair portable rebuild including original replay files',
                csf_pairs=len(xx),input_files=len(pairs),seen_pairs=(same+different)//2,repeat_check=True,
                already_present_same_bytes=same,already_present_equivalent_encoding=different,
                sha_import=imp.sha(root/'mix_import.py'),sha_reader=imp.sha(Path(m.__file__)),sha_manifest=imp.sha(root/'catalog/CSF-train.jsonl'),
                arrays=stats,seconds=round(time.monotonic()-t,1))
    assert not temp.exists()
    return tested
if __name__=='__main__':
    if not __debug__:raise ValueError
    root=Path(__file__).resolve().parent
    check=test(root,*map(Path,sys.argv[1:]))
    receipt=root/'portable_m_check.json'
    if receipt.is_file():
        original=imp.read(receipt)
        assert all(check[k]==v for k,v in original.items() if k!='seconds')
    else:imp.dump(receipt,check)
    print(json.dumps(check,indent=1))
