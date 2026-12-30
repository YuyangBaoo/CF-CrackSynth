"""Review the label-restoration experiment. No training images are needed."""
import argparse
from contextlib import chdir
import hashlib
import json
import sys
import zipfile
import statistics
import tempfile
from pathlib import Path
from offline_tools import records, number, setup, verify, unpack, sha, tables

HERE=Path(__file__).resolve().parent
setup(HERE)
TAGS="full,edits,random,top,whole,entropy"
FIELDS=("bridge","uk","concrete","distress")
INDEX=[str(i)+"_"+str(j) for i in range(5) for j in range(3)]


def basic():
    f=HERE/"results"
    verify(HERE,HERE/"SHA256SUMS")
    selected=records(f/"per_fit.csv")
    assert len(selected)==195
    directions=records(f/"restoration.csv")
    models=records(f/"models.csv")
    assert len(directions)==720 and len(models)==1260
    g={(r["panel"],r["match"],r["arm"]):float(r["r1"]) for r in models}
    assert len(g)==len(models)
    for row in selected:
        for d in FIELDS:
            k=d,row["match"],row["arm"]
            r=row[d+"_r1"]
            assert 0<=float(r)<=1 and 0<=float(row[d+"_ap"])<=1
            if k in g:number(r,g[k])
    def diff(d,a,b):
        return [100*(g[d,i,a]-g[d,i,b]) for i in INDEX]
    changes=records(f/"comparisons.csv")
    assert len(changes)==240
    for k in records(f/"summary.csv"):
        a,t=k["objective"],k["disclosure"]
        rows=[r for r in directions if r["approach"]==a and r["disclosure"]==t]
        assert len(rows)==60 and len({(r["source"],r["target"],r["seed"]) for r in rows})==60
        for key,tag in [("unobserved","before"),("restored","after"),("delta","change")]:
            number(k[key],statistics.mean(float(r[tag]) for r in rows))
        if a=="union":
            print(t,"validation gain",round(float(k["unobserved"]),4),"to",round(float(k["restored"]),4))
        for d in FIELDS:
            baseline=diff(d,a,"direct")
            after=diff(d,t+"_"+a,t)
            vals=[x-y for x,y in zip(after,baseline)]
            [r]=[v for v in changes if v["panel"]==d and v["disclosure"]==t and
                 v["approach"]==a and v["comparison"]=="interaction"]
            number(r["r1_pp"],statistics.mean(vals))
            assert int(r["usable"])==2000
            if a=="union" and t=="full":print(d,"interaction (pp)",round(float(r["r1_pp"]),4))
    items=records(HERE/"inventory.csv")
    assert len(items)==len({r["key"] for r in items})==375
    files={r["state"] for r in items}
    assert {r["state"] for r in models}<=files and len(files)==375
    print("Checked 375 fits and 1,500 field scores in two diagnostic series.")


def arrays(directory):
    import restore_report, matched_response
    base=Path(directory)
    with tempfile.TemporaryDirectory(prefix="carrier_") as tmp:
        root=Path(tmp)
        for file, h in verify(base,HERE/"SCORE_ASSETS.sha256").items():
            unpack(base/file,root)
        with chdir(HERE):
            restore_report.report(root,root/"summary_A")
            restore_report.matched(root,root/"summary_B",TAGS,"012",root/"trial_matched")
            matched_response.verify(root,root,root/"summary_C")
        for f in sorted(root.glob("summary_*/*.csv")):tables(HERE/"results"/f.name,f)
        for rec in records(HERE/"inventory.csv"):
            assert sha(root/rec["location"]/"fit"/(rec["key"]+".json"))==rec["fit_sha256"]


def weights(file):
    file=Path(file)
    expected={n:h for h,n in (r.split("  ") for r in
                       (HERE/"MODEL_ASSETS.sha256").read_text().splitlines())}
    assert sha(file)==expected[file.name]
    known=[r for r in records(HERE/"inventory.csv") if r["archive"]==file.name]
    assert len(known)==25
    with zipfile.ZipFile(file) as z:
        assert len(z.namelist())==len(set(z.namelist()))==51
        content={n:h for h,n in (v.split("  ") for v in
                     z.read("SHA256SUMS").decode("utf8").splitlines())}
        assert len(content)==50
        for r in known:
            with z.open(r["location"]+"/weights/"+r["state"]+".pt") as f:
                assert hashlib.file_digest(f,"sha256").hexdigest()==content[f.name]
            data=z.read(r["location"]+"/fit/"+r["key"]+".json")
            assert hashlib.sha256(data).hexdigest()==r["fit_sha256"]
            assert json.loads(data)["state"]==r["state"]
    print(file.name,"25 states and 25 training records verified")


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--scores")
    ap.add_argument("--weights",nargs="+")
    args=ap.parse_args()
    basic()
    if args.scores:arrays(args.scores)
    for f in args.weights or []:weights(f)
