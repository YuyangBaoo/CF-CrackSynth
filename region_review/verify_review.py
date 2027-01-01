"""Verify the numerical archive and reproduce the reported JSON values. Python + NumPy."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib,json,math,os,sys,subprocess

ROOT=Path(__file__).resolve().parent


def verify_files():
    manifest=ROOT.parent/"SHA256SUMS"
    lines=manifest.read_text(encoding="utf8").splitlines()
    files=set()
    for text in lines:
        value,name=text.split("  ",1)
        f=(ROOT.parent/name).resolve()
        assert ROOT.parent in f.parents and f not in files and f.is_file(),name
        files.add(f)
        with f.open("rb") as src:
            assert hashlib.file_digest(src,"sha256").hexdigest()==value,name
    print("SHA256 verified",len(files),flush=True)


def compare_json(x,y,path=""):
    if type(x) in (int,float) and type(y) in (int,float):
        if type(x)==type(y)==int:assert x==y,(path,x,y)
        else:assert math.isclose(x,y,abs_tol=1e-7,rel_tol=1e-9),(path,x,y)
        return 1
    assert type(x)==type(y),path
    if isinstance(x,dict):
        assert x.keys()==y.keys(),path
        return sum(compare_json(t,y[k],path+"/"+k)for k,t in x.items())
    if isinstance(x,list):
        assert len(x)==len(y),path
        return sum(compare_json(a,b,path+"/"+str(k))for k,(a,b)in enumerate(zip(x,y)))
    assert x==y,(path,x,y)
    return 0


def launch(tool,*args):
    env=os.environ.copy()
    env.update(OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,"-B",tool+".py",*args],cwd=ROOT,env=env,check=True)


def verify_jobs(work,jobs,data):
    total=0
    for tool,code,params in jobs:
        path=work/(code+".json")
        launch(tool,data,str(path),*params)
        count=compare_json(json.loads((ROOT/"expected"/path.name).read_bytes()),json.loads(path.read_bytes()))
        print("matched",code,count,flush=True)
        total+=count
    print("verified",len(jobs),"reports,",total,"numeric fields",flush=True)


if __name__=="__main__":
    if not __debug__:raise RuntimeError("Assertions must be enabled")
    verify_files()
    launch("traces28","num28")
    jobs=[
        ("results28","development28",["--mode","dev"]),
        ("audit28","prior_audit28",["--old"]),
        ("roc_bounds28","dev_bounds28",["--historical"]),
        ("exchange28","prior_exchange28",["--old"]),
        ("results28","test28",[]),
        ("audit28","final_audit28",[]),
        ("frequency_results28","frequency28",[]),
        ("inside28","inside28",[]),
        ("shape28","shape28",[]),
        ("exchange28","exchange28",[]),
        ("roc_bounds28","bounds28",[])
    ]
    with TemporaryDirectory() as tmp:verify_jobs(Path(tmp),jobs,"num28")
