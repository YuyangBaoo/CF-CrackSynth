"""Check counterpart files and all local metadata of the later freeze.
The training server separately verifies the tensor files before evaluation.
"""
from pathlib import Path
from deep_lock import validate,sha,read
import sys
def check(root):
    path=root/'freeze.json';rec=validate(path)
    for item in rec['models'].values():
        assert sha(root/'models'/item['record'])==item['record_hash']
    for rel,h in rec['metadata'].items():assert sha(root/'models'/rel)==h
    assert sha(root/'smoke/checked.json')==rec['smoke']
    print('verified',sha(path),rec['utc'],len(rec['models']),'records',len(rec['weights']),'states',len(rec['metadata']),'auxiliary files.')
if __name__=='__main__':check(Path(sys.argv[1]))
