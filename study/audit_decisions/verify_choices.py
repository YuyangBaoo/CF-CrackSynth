"""Check that declared signs and cutoffs agree with the restricted evidence.
This test never uses the full labels or full performance values.
"""
from pathlib import Path
import zipfile
import hashlib
import csv
import json
import sys

IDS=[str(i)+"_"+str(j) for i in range(5) for j in range(3)]
TESTS={"direct","shuffle","hard","confidence","single","replacement"}

def sha(z):
    return hashlib.sha256(z).hexdigest()

def run(root):
    root=Path(root)
    inv=root.parent/"audit_inputs"/"record.json"
    report=json.loads(inv.read_bytes())
    assert sha(inv.read_bytes())=="b83db909ee811ba39b24038249bafaf979f3b7b474152471c9c5148eef884d14"
    receipt=json.loads((root/"receipts.json").read_bytes())
    assert len(receipt)==602 and len(set(receipt))==len(receipt)
    with zipfile.ZipFile(root/"ledger.zip")as z:
        names=z.namelist()
        assert len(set(names))==len(names)
        assert set(names)=={"sealed/"+k for k in receipt if k.endswith(".json")} | {
            "cutoffs/"+d+"/"+k+".json" for k in IDS for d in ("tunnel","sz")
        }
        for n in names:
            if n.startswith("sealed/"):
                assert sha(z.read(n))==receipt[n[7:]]
        for d in ("tunnel","sz"):
            p=json.loads(z.read("sealed/"+d+"/cumulative.json"))
            assert p["panel"]["manifest"]==report["test"][d]["manifest"]
            for key in IDS:
                s=d+"/"+key+"/result.json"
                r=json.loads(z.read("sealed/"+s))
                cut=json.loads(z.read("cutoffs/"+d+"/"+key+".json"))
                assert r["match"]==cut["match"]==key
                assert r["panel"]==p["panel"] and set(r["comparisons"])==TESTS
                assert cut["receipt"]==receipt[s]
                x=r["comparisons"]["direct"]
                assert cut["adopt"]==("union"if x["bounds"]["direction"]==1 else"direct")
                assert cut["pixel_cost"]==x["with_probes"]["area"]
                for t in ("union","direct"):
                    item=cut["results"][t]
                    a=item["policies"]["verified"]
                    assert 100*a["fp"] <= item["negative_min"]
                    if a["next_false"] is not None:
                        assert 100*a["next_false"] > item["negative_min"]
        for scope,tail,keys in [("full","",TESTS),("inspect","inspect/",{"direct"})]:
            with (root/(scope+".csv")).open(encoding="utf8",newline="")as f:
                rows=list(csv.DictReader(f))
            ids={(d,k,t)for d in ("tunnel","sz")for k in IDS for t in keys}
            assert len(rows)==len(ids)
            assert {(r["panel"],r["match"],r["test"])for r in rows}==ids
            for r in rows:
                assert not {"reference","delta","correct","covered","positives"}.intersection(r)
                k="sealed/"+r["panel"]+"/"+r["match"]+"/"+tail+"result.json"
                evidence=json.loads(z.read(k))["comparisons"][r["test"]]
                window=evidence["bounds"]["shared"]
                assert int(r["decision"])==evidence["bounds"]["direction"]
                assert int(r["queried"])==evidence["with_probes"]["area"]
                assert int(r["neg_sample"])==evidence["probe"]["negative"]
                if window:
                    assert all(float(r[q])==100*window[q]for q in ("lo","hi"))
                else:
                    assert int(r["decision"])==0
            print(scope,len(rows),"checked")
    print("H",sha((root/"receipts.json").read_bytes()))

if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else Path(__file__).resolve().parent)
