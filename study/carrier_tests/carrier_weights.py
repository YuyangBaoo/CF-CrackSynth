"""Build a per-start archive of the diagnostic control fits. No images or masks.
Each archive covers 13 base and 12 matched fits with the same starting state.
All model files are plain PyTorch state dictionaries. No native label arrays or
cache paths enter a weight archive. The reader uses weights_only=True.
"""
import sys
from pathlib import Path
import hashlib
import json
import zipfile

def sha(f):
    with Path(f).open("rb") as h:
        return hashlib.file_digest(h,"sha256").hexdigest()


def inventory(a, b, ident):
    assert len(ident)==3 and ident[0] in "01234" and ident[1]=="_" and ident[2] in "012"
    files={}
    basis=None
    for top,n in [(Path(a),13),(Path(b),12)]:
        matches=sorted((top/"fit").glob(ident+"_*.json"))
        assert len(matches)==n
        for fit in matches:
            meta=json.loads(fit.read_bytes())
            assert meta["seed"]==int(ident[2]) and fit.stem==ident+"_"+meta["arm"]
            assert len(meta["state"])==64 and set(meta["state"])<=set("0123456789abcdef")
            common=(meta["anchor"],meta["production"],meta["carrier_digest"],meta["source_digest"])
            if basis is None:
                basis=common
            assert common==basis
            weight=top/"weights"/(meta["state"]+".pt")
            files[top.name+"/weights/"+weight.name]=weight
            files[top.name+"/fit/"+fit.name]=fit
    assert len(files)==50
    return files


def pack(folder, keys):
    import anchors
    import torch
    root=Path(folder)
    root.mkdir(exist_ok=True)
    for code in keys.split(","):
        files=inventory("trial_tiles","trial_matched",code)
        out=root/("carrier_"+code+".zip")
        assert not out.exists()
        refs={}
        with zipfile.ZipFile(out,"x",zipfile.ZIP_DEFLATED,compresslevel=1) as archive:
            for name, file in sorted(files.items()):
                if file.suffix==".pt":
                    state=torch.load(file,map_location="cpu",weights_only=True)
                    assert anchors.state_hash(state)==file.stem
                    assert all(isinstance(t,torch.Tensor) for t in state.values())
                    del state
                refs[name]=sha(file)
                archive.write(file,name)
            archive.writestr("SHA256SUMS","".join(f"{v}  {k}\n" for k,v in sorted(refs.items())))
        with zipfile.ZipFile(out) as archive:
            for name,expected in refs.items():
                with archive.open(name) as f:
                    assert hashlib.file_digest(f,"sha256").hexdigest()==expected
        print(out.name,len(files),out.stat().st_size,sha(out),flush=True)


if __name__=="__main__":
    pack(*sys.argv[1:])
