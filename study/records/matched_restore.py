"""Verify the 15 alternative source weights, optionally stage them for mix-pilot.
The original analysis inputs are immutable. Extraction is restricted to the exact
names and model bytes specified by the numerical record.
"""
import sys,shutil,zipfile,tempfile
from pathlib import Path
from mix_design import D,sha,HERE,read,validate,design
from weight_inventory import names
def check(path,project=None):
    directory=HERE/'mix'
    tag,_=validate(directory)
    expected={};via={}
    for k in ['plan','pairs','control']:via[Path(k+'.json')]=directory/(k+'.json')
    data=read(directory/'pairs.json')
    assert data['plan']==tag and data==read(HERE/'portable_m_check.json')['arrays']
    for s in D:
        for seed in range(3):
            f=Path('source')/s/(str(seed)+'.json')
            info=read(directory/f)
            key=Path('mix')/f.with_suffix('.pt')
            assert info['source']==s and info['schedule']['seed']==seed and info['plan']==tag
            assert info['pool']==sha(directory/'pairs.json')
            ref=directory/'real_meta'/s/(str(seed)+'.json')
            assert info['control']==sha(ref) and info['schedule']==design(read(ref)['N'],seed)
            expected[key.as_posix()]=info['checkpoint']
            via[f]=directory/f
            if project:
                alt=project/'A'/s/str(seed)/'anchor.json'
                if not alt.is_file() or sha(alt)!=sha(ref):
                    raise ValueError('The optional shortcut requires the real-only records from bundle 17.')
    with zipfile.ZipFile(path)as archive:
        assert len(expected)==15 and names(archive)==expected
        if project:
            project=project.resolve()
            dest=project/'mix'
            if not project.is_dir() or dest.exists() or dest.is_symlink():
                raise ValueError('Install only before the pilot in a project with no mix directory.')
            with tempfile.TemporaryDirectory(prefix='matched-',dir=project)as tmp:
                stage=Path(tmp)/'mix'
                for f,src in via.items():
                    dst=stage/f
                    dst.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copy2(src,dst)
                    assert sha(dst)==sha(src)
                for k,h in expected.items():
                    dst=Path(tmp)/k
                    assert dst.resolve().is_relative_to(stage.resolve())
                    with archive.open(k)as a,dst.open('xb')as b:shutil.copyfileobj(a,b)
                    assert sha(dst)==h
                if dest.exists():raise FileExistsError(dest)
                stage.rename(dest)
    print('validated',len(expected),'matched source tensors',sha(path),'staged' if project else 'verify only')
if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    check(*map(Path,sys.argv[1:]))
