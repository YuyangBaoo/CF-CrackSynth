"""Record the delivered label modes and encodings, without reading any predictions."""
from pathlib import Path
from collections import Counter
from PIL import Image
from io import BytesIO
import numpy as np,json
from final_sources import Source
from point_checks.files import read,save

def describe(k):
    rows=read(Path("surveys")/k/"index.json")["rows"]
    data={}
    with Source(Path("sources"),k) as arc:
        for row in rows:
            im=Image.open(BytesIO(arc.content(row["label"])))
            a=arc.crop(im,row)
            assert a.size==(row["w"],row["h"])
            pix=np.asarray(a.convert("L"))
            if im.mode not in ("1","L"):
                comp=np.asarray(a.convert("RGB"))
                assert np.all(comp==comp[...,:1]),(row["label"],im.mode)
            if k=="laser":assert np.all((pix==0)|(pix==255))
            label="empty" if pix.max()==0 else "bit" if pix.max()==1 else "byte"
            label+="-binary" if np.all((pix==0)|(pix==pix.max())) else "-fractional"
            group=data.setdefault(row["family"],Counter())
            group[(im.mode+"."+label)]+=1
    print(k,data)
    return data

if __name__=="__main__":save("labels28.json",{k:describe(k)for k in ("liu","laser")})
