"""Fetch the prespecified 20 shards only when the full cross-device freeze validates.
No annotation, metadata or image decoding. PYTHONPATH=core or place next to core/.
"""
import os,sys,json,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import cif_full as cf,seal3
def utc():return datetime.now(timezone.utc).isoformat()
def fetch(r):
    for i in range(5):
        try:
            return cf.fetch(r,root,tries=3).name
        except (OSError,TimeoutError,ConnectionError,EOFError) as err:
            print('retry',r['rank'],i,type(err).__name__,flush=True)
            time.sleep(6*(i+1))
    raise RuntimeError(r['path'])
if __name__=='__main__':
    lockfile=Path(sys.argv[1]);root=Path(sys.argv[2])
    assert __debug__, 'Run with assertions on'
    lock=seal3.validate(lockfile)
    assert len(lock['models'])==195
    plan=cf.fixed()['test_full']; assert len(plan)==20
    root.mkdir(exist_ok=True,parents=True)
    info=root/'download_started.json'
    if info.exists():assert seal3.read(info)['lock']==cf.fingerprint(lockfile)
    else:
        assert not any(root.glob('*.parquet')) and not any(root.glob('*.partial'))
        seal3.save(info,dict(lock=cf.fingerprint(lockfile),start=utc(),model_count=195,panel=plan))
    print('verified freeze',cf.fingerprint(lockfile),flush=True)
    with ThreadPoolExecutor(4) as pool:
        run=[pool.submit(fetch,r) for r in plan]
        for f in as_completed(run):
            if f.exception():print('failure',type(f.exception()).__name__,flush=True)
            else:print('verified',f.result(),flush=True)
    if any(f.exception() for f in run):raise RuntimeError('incomplete download')
    files={cf.verify(root/Path(r['path']).name,r).name:r['sha256'] for r in plan}
    done=root/'download_verified.json'
    if not done.exists():seal3.save(done,dict(lock=cf.fingerprint(lockfile),end=utc(),verified=files))
    else:assert seal3.read(done)['verified']==files
    print('verified total',len(files),flush=True)
