"""Offline checks of archives and tables in a clean checkout. Run without -O."""
import hashlib
from pathlib import Path, PurePosixPath
import csv, json, math, re, sys, zipfile, shutil

def setup(here):
    assert __debug__
    for suffix in ["one_view","registration","evaluation","records/core","records","follow_checks","follow_inputs","audit_protocol","audit_inputs","audit_cutoff","audit_windows","carrier_tests","audit_results","evidence"]:
        p=here.parent/suffix
        if p.is_dir():
            sys.path.append(str(p))

def sha(f):
    with Path(f).open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()

def verify(directory,manifest):
    directory=Path(directory)
    record={}
    for line in Path(manifest).read_text(encoding="utf-8").splitlines():
        h, name=line.split("  ",1)
        assert re.fullmatch("[0-9a-f]{64}",h) and name not in record
        p=directory/name
        assert p.resolve().is_relative_to(directory.resolve())
        assert p.is_file() and sha(p)==h,name
        record[name]=h
    assert record
    return record

def records(path):
    with Path(path).open("r",encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def number(x,y):
    if x==y:return
    try:
        assert math.isclose(float(x),float(y),abs_tol=1.e-10,rel_tol=2.e-11),(x,y)
    except (TypeError,ValueError) as e:raise AssertionError((x,y)) from e

def same(a,b):
    if isinstance(a,dict):
        assert sorted(a)==sorted(b)
        for k in a:same(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b):same(x,y)
    else:number(a,b)

def tables(a,b):
    data=records(a)
    assert len(data)>0
    same(data,records(b))
    print(Path(a).name, len(data), "rows")

def unpack(archive,dst,permitted=("json","npy","npz","csv","txt")):
    root=Path(dst)
    with zipfile.ZipFile(archive)as z:
        names=z.namelist()
        assert len(names)==len(set(names))
        for name in names:
            p=PurePosixPath(name)
            if (not re.fullmatch(r"[\w\-/\.]+",name) or ".." in p.parts
                or p.is_absolute() or p.suffix[1:] not in permitted):
                raise ValueError(name)
            dst=root/name
            assert dst.resolve().is_relative_to(root.resolve())
            dst.parent.mkdir(exist_ok=True,parents=True)
            with z.open(name) as src,dst.open("xb") as f:shutil.copyfileobj(src,f)
