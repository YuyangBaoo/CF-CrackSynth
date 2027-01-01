"""Study-specific public archives. Image selection uses names and RGB only."""
from zipfile import ZipFile
from pathlib import Path,PurePosixPath
import csv,hashlib,io,re,math
from collections import defaultdict
import numpy as np
from PIL import Image,ImageDraw
from point_checks.files import verify,read

ORDER=("seg","liu","laser")
FAMILIES=("AEL","CrackSegNet","GAPS384","IR","concreteCrack","crackunet")
EXCLUDE=("CRACK500","CFD","DeepCrack","cracktree200")
CHECKSUM={"laser":"c7ce61d1536a45dd7754bf796aca0286d8ab3e7a9f18bec02b6bea1c511947c2",
          "seg":"814b566d61e890024d15f22a3e6b14e252f781ab83f60a8d59e6684817efecdc"}


class Source:
    def __init__(self,folder,k,verify_archive=True):
        self.name=k
        prop=folder/(k+".zip")
        if verify_archive:
            if k in CHECKSUM:
                verify(prop,CHECKSUM[k])
            else:
                assert k=="liu"
                with prop.open("rb") as f:
                    assert hashlib.file_digest(f,"md5").hexdigest()=="a66b754675da8cb04928aefec76a72be"
        self.archive=ZipFile(prop)
        self.files=set(self.archive.namelist())
        assert len(self.files)==len(self.archive.namelist())
        self.excluded=[]
        self.candidates=None

    def __enter__(self):return self

    def __exit__(self,*x):
        self.archive.close()

    def pairs(self):
        if self.candidates is not None:return self.candidates
        k=self.name
        rows=[]
        if k=="seg":
            group=defaultdict(list)
            for name in sorted(x for x in self.files if x.endswith(".jpg")):
                m=re.fullmatch(r"images/(train|test|val)/([0-9]+)\.rf\.[A-Za-z0-9]+\.jpg",name)
                assert m,name
                split,num=m.groups()
                group[int(num)].append(dict(panel=k,image=name,label="labels/"+name[7:-4]+".txt",
                                            split=split,num=int(num),family="seg"))
            assert sum(map(len,group.values()))==4029 and len(group)==1549
            for ix,num in enumerate(sorted(group)):
                choices=sorted(group[num],key=lambda r:(("test","val","train").index(r["split"]),r["image"]))
                name="seg-%03d"%(ix//32)
                rows.append(dict(**choices[0],group=name))
                self.excluded.extend(dict(**r,reason="repeated-stem",match=choices[0]["image"]) for r in choices[1:])
        elif k=="liu":
            buckets=defaultdict(list)
            for name in sorted(n for n in self.files if n.endswith(".jpg")):
                m=re.fullmatch(r"RGB image/(.+)-\((\d+)\)\.jpg",name)
                assert m,name
                family,num=m.groups()
                row=dict(panel=k,image=name,label="ground truth/"+PurePosixPath(name).stem+".png",
                         family=family,num=int(num))
                if family in EXCLUDE:self.excluded.append(dict(**row,reason="known-family"))
                else:buckets[family].append(row)
            assert set(buckets)==set(FAMILIES)
            for family in FAMILIES:
                for j,row in enumerate(sorted(buckets[family],key=lambda r:r["num"])):
                    rows.append(dict(**row,group="%s-%03d"%(family,j//32)))
            assert len(rows)==2860 and len(self.excluded)+len(rows)==7089
        elif k=="laser":
            parent="CVM_link_crack_density_dataset_v1/"
            info=self.archive.read(parent+"index.csv").decode("utf-8-sig")
            for item in sorted(csv.DictReader(io.StringIO(info)),key=lambda r:r["image_id"]):
                rows.append(dict(panel=k,image=parent+item["intensity_file"],label=parent+item["crack_map_file"],
                                 family="laser",num=int(item["image_id"][1:]),group=item["section_id"],
                                 left=int(item["valid_x0_px"]),right=int(item["valid_x1_px"]),
                                 raw_width=int(item["width_px"]),raw_height=int(item["height_px"])))
            assert len(rows)==150
        else:raise KeyError(k)
        assert all(r["image"] in self.files and r["label"] in self.files for r in rows+self.excluded)
        assert len(rows)==len(set(r["image"] for r in rows))==len(set(r["label"] for r in rows))
        self.candidates=rows
        return rows

    def content(self,name):return self.archive.read(name)

    def crop(self,im,r):
        if self.name=="laser":
            assert im.size==(r["raw_width"],r["raw_height"]) and 0<=r["left"]<r["right"]<=im.width
            im=im.crop((r["left"],0,r["right"],im.height))
        return im

    def photo(self,r):
        with Image.open(io.BytesIO(self.content(r["image"]))) as im:
            return self.crop(im,r).convert("RGB")

    def polygons(self,r):
        h,w=r["h"],r["w"]
        for row in self.content(r["label"]).decode("utf-8-sig").splitlines():
            if not row.strip():continue
            cat,*xy=map(float,row.split())
            assert cat==0 and len(xy)>=6 and not len(xy)%2
            assert all(math.isfinite(q) and -1e-5<=q<=1+1e-5 for q in xy)
            yield [(max(0.,min(w-1.,x*w)),max(0.,min(h-1.,y*h)))for x,y in zip(xy[::2],xy[1::2])]

    def reference(self,r):
        if self.name=="seg":
            image=Image.new("1",(r["w"],r["h"]))
            pen=ImageDraw.Draw(image)
            for a in self.polygons(r):pen.polygon(a,fill=1)
            y=np.asarray(image)
        else:
            with Image.open(io.BytesIO(self.content(r["label"]))) as im:
                a=np.asarray(self.crop(im,r).convert("L"))
            if self.name=="laser":
                assert np.all((a==0)|(a==255))
                y=a==255
            else:y=a>0 if a.max()<=1 else a>=128
        assert y.shape==(r["h"],r["w"])
        return y.astype("u1")

    def at(self,r,pos):
        return self.reference(r).ravel()[pos]
