"""Independent photographs. Overlay exact native pixel decisions as separate vector paths.
Neither the reference nor the prediction is dilated, edited or thinned in the figure.
"""
from graphic import *
from zipfile import ZipFile
import hashlib,io
from native_scores import owners,encode_mask
def rectangle_cover(z):
    # Merge row runs into vertical rectangles, preserving each native cell exactly.
    p=np.pad(z,((0,0),(1,1)))
    edge=p[:,:-1]!=p[:,1:]
    cache={}
    total=0
    for i,x in enumerate(edge):
        now={tuple(v)for v in np.flatnonzero(x).reshape(-1,2)}
        for key in sorted(cache.keys()-now):
            a,b=key;r=cache.pop(key)
            total+=(b-a)*(i-r)
            yield int(a),r,int(b-a),i-r
        for k in sorted(now-cache.keys()):cache[k]=i
    for (a,b),r in sorted(cache.items()):
        total+=(b-a)*(len(z)-r)
        yield int(a),r,int(b-a),len(z)-r
    assert total==z.sum()

TP="#5AF5BC";FN="#206CBE";FP="#FF982F"

def overlay(p,raster,gt,pred,x,y,w):
    assert raster.shape[:2]==gt.shape==pred.shape
    p.img(raster,x,y,w)
    scale=w/gt.shape[1]
    for m,code in ((gt&~pred,FN),(pred&~gt,FP),(pred&gt,TP)):
        c=p.c; c.saveState()
        c.setFillColor(col(code))
        path=c.beginPath()
        for j,i,u,v in rectangle_cover(m):
            path.rect(x+j*scale,p.h-y-(i+v)*scale,u*scale,v*scale)
        c.drawPath(path,fill=1,stroke=0)
        c.restoreState()
    p.rect(x,y,w,w*gt.shape[0]/gt.shape[1],None,RULE,.45)

def detail(changed,gt,h,w):
    # Sum over native-resolution rectangles, then prefer more reference pixels, then row-major.
    x=np.pad(changed,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    y=x[h:,w:]-x[h:,:-w]-x[:-h,w:]+x[:-h,:-w]
    ii,jj=np.where(y==y.max())
    lab=np.pad(gt,((1,0),(1,0))).cumsum(0,dtype=np.int32).cumsum(1,dtype=np.int32)
    z=lab[ii+h,jj+w]-lab[ii,jj+w]-lab[ii+h,jj]+lab[ii,jj]
    k=z.argmax()
    i,j=ii[k],jj[k]
    assert y[i,j]>0
    return int(i),int(j),int(y[i,j])

def pick(key):
    k=key-1
    folder=UK
    meta=read(L/"masonry.json")[str(key)]
    src=meta["source"]
    with ZipFile(folder/"masonry_crack_images.zip")as za,ZipFile(folder/"masonry_crack_masks.zip")as zb:
        im=Image.open(io.BytesIO(za.read(src["file"]))).convert("RGB")
        assert hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()==meta["digest"]
        assert hashlib.sha256(zb.read(src["mask"])).hexdigest()==meta["annotation"]
        gt=np.asarray(Image.open(io.BytesIO(zb.read(src["mask"]))).convert("L"))==255
    image=np.array(im)
    assert gt.shape==image.shape[:2]==(3000,4000)
    assert encode_mask(gt).sum()==gt.sum()
    layers=[image,gt];rows=[]
    for mode in ("direct","union"):
        f=L/"scores"/("0_0_"+mode+".json")
        log=read(f)
        file=f.with_suffix(".npz")
        assert hashlib.sha256(file.read_bytes()).hexdigest()==log["rows_sha256"]
        with np.load(L/"cases"/file.name)as d:
            assert d["hash"].item()==log["model"]["logits"]
            index=d["indices"].tolist().index(k)
            z=d["logits"][index]
            cut=log["cuts"]["0.01"]["logit"]
            est=(z>cut)[np.ix_(owners(gt.shape[0]),owners(gt.shape[1]))]
            assert not np.any(z==cut)
        with np.load(file) as d:
            tp=int((est&gt).sum());fp=int((est&~gt).sum())
            assert gt.sum()==d["pos"][k] and tp==d['whole_tp'][k] and fp==d['whole_fp'][k]
        rows.append([tp,fp])
        layers.append(est)
    a,b=layers[-2:]
    case=read(PUB/"evidence/field/examples.json")["uk"]["higher"if key==41 else "lower"]["selected"]
    assert case["id"]==meta["id"]
    assert abs((rows[1][0]-rows[0][0])/gt.sum()-case["delta"])<1e-11
    return layers,rows

def figure():
    license="K. A. Storey and A. L. Snowball (2026), Annotated image dataset of masonry building cracks, nos. 041 and 019. https://doi.org/10.5281/zenodo.18458458. CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Adaptations include framing, crops and color-coded prediction overlays."
    p=Plate(5,638,"Two matched masonry decisions",photo=license)
    notes={}
    for j,key in enumerate([41,19]):
        (photo,gt,da,db),full=pick(key)
        u=4+255*j;L0=241
        hh,ww=768,1024
        a,b,changed=detail(gt&(da^db),gt,hh,ww)
        window=np.s_[a:a+hh,b:b+ww]
        count=[]
        p.panel(10,"ab"[j],f"Masonry {key:03d}",u,L0,12.25)
        p.img(photo,u,22,L0,frame=RULE,dpi_limit=470)
        t=L0/4000
        p.high(u+t*b,22+t*a,t*ww,t*hh)
        # Mark the largest 8-connected set of changed true pixels, irrespective of sign.
        from scipy.ndimage import label
        idx,ncc=label((gt&(da^db))[window],structure=np.ones((3,3)))
        component=idx==np.bincount(idx.ravel())[1:].argmax()+1
        ii,jj=np.nonzero(component)
        cy,cx=(ii.mean()+.5)*L0/ww,(jj.mean()+.5)*L0/ww
        assert len(ii)==(521 if key==41 else 79)
        for i,(name,m) in enumerate(zip(["Direct","Paired"],[da,db])):
            y=225+i*201
            g=gt[window];v=m[window]
            count.append([int((g&v).sum()),int((~g&v).sum())])
            p.panel(y-10,"cdef"[i*2+j],name,u,L0,11.9)
            overlay(p,photo[window],g,v,u,y,L0)
            # The tip stops beside the labeled pixels. All reference and overlay areas are unchanged.
            xt=u+cx-4.1; yt=y+cy
            assert not component[:, :int((xt-u)*ww/L0)+2].any()
            p.line(xt-24,yt,xt-5.4,yt,DARK,2.6)
            p.line(xt-24,yt,xt-5.4,yt,WHITE,1.12)
            p.poly([(xt-6.8,yt+3.8),(xt,yt),(xt-6.8,yt-3.8)],WHITE,DARK,.86)
        notes[str(key)]=dict(origin=[a,b],height=hh,width=ww,label=int(gt.sum()),croplabel=int(g.sum()),full=full,shown=count,changed=changed,pointed=[len(ii),int((component&da[window]).sum()),int((component&db[window]).sum())])
        print(key,notes[str(key)])
    for loc,code,title in [(44,TP,"Detected crack"),(210,FN,"Missed crack"),(379,FP,"False alarm")]:
        p.swatch(loc,623,code,title,11.45)
    p.finish()
    (A/"masonry.json").write_text(json.dumps(notes,indent=1))
if __name__=="__main__":figure()
