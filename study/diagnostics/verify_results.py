"""Verify the unabridged archive without GPU access, network, training or original photographs."""
from pathlib import Path
import os,csv,sys,math,tempfile
for env in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ.setdefault(env,'1')
from check_tables import verify,load
B=Path(__file__).resolve().parent
sys.path.insert(0,str(B/'rep'))
from check_inputs import verify as inputs
from operating_check import run as operating
from spatial_check import comparisons,bounds,padding
from padding_check import masking
from grid_check import grid
from dark_check import dark
from timeline_check import audit as timeline
from variation import run as variation
from view_profiles import check as profile_check
def same(x,y):
    if x==y:return True
    try:return math.isclose(float(x),float(y),abs_tol=1e-10,rel_tol=1e-9)
    except ValueError:return False
def run(base,work):
    assert (base/'panelcache/ready.json').is_file(), 'Use the unpacked full numerical archive'
    verify(base)
    inputs(base)
    profile_check()
    timeline(base,work)
    operating(base,False,work)
    padding(base,work)
    grid(base,work)
    dark(base,work)
    masking(base,work)
    bounds(base,work)
    comparisons(base,'ABCD',work)
    variation(work)
    reference=B/'rep/report'
    assert {p.name for p in work.glob('*.csv')}=={p.name for p in reference.glob('*.csv')}
    count=0
    for p in sorted(work.glob('*.csv')):
        a=load(p);b=load(reference/p.name)
        assert len(a)==len(b) and len(a)>0,p.name
        for i,(m,n)in enumerate(zip(a,b,strict=True)):
            assert m.keys()==n.keys()
            for k in m:
                assert same(m[k],n[k]),(p.name,i,k,m[k],n[k])
                count+=1
    print('Reproduced',len(list(work.glob('*.csv'))),'reports and compared',count,'fields.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not disable assertions')
    base=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:
        work=Path(sys.argv[2]);work.mkdir(exist_ok=False,parents=True)
        run(base,work)
    else:
        with tempfile.TemporaryDirectory()as st:run(base,Path(st))
