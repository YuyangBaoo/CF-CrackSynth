"""Two examples from the original paper. Full-frame predictions from the common-carrier fits.
All six cutoffs are matched on their respective destination panels. No image-specific adjustment.
"""
from graphic import *
TP="#5AF5BC";FN="#206CBE";FP="#FF982F"
def compare(bg="#14242D"):
    x=np.load(L/'historical.npz',allow_pickle=False)
    summary={}
    p=Plate(3,498,'Matched false-positive rates on two original transfer examples')
    keys=["H","direct","union"]
    stats=[[(23,989),(36,1489),(26,1507)],[(220,908),(345,1161),(375,1197)]]
    for row,(tag,title)in enumerate([("01","CrackTree260   →   CRACK500    /    800"),("40","S2DS   →   CrackTree260    /    21")]):
        gt=archived_mask({"01":"crack500/test/000800","40":"cracktree260/test/000021"}[tag])
        side=64
        da,db=[x[tag+"_"+h]>x[tag+"_"+h+"_cut"][0] for h in ('direct','union')]
        sums=np.pad((da^db)&gt,((1,0),(1,0))).cumsum(0).cumsum(1)
        c=sums[side:,side:]-sums[:-side,side:]-sums[side:,:-side]+sums[:-side,:-side]
        rr,cc=np.unravel_index(c.argmax(),c.shape)
        local=np.s_[rr:rr+side,cc:cc+side]
        v=10+240*row
        p.text(3,v,title,12.35,INK,True)
        p.right(501,v,format(int(gt.sum()),",")+" crack pixels",10.7,MID)
        p.line(3,v+11,501,v+11,RULE,.64)
        for k,(mode,label)in enumerate(zip(keys,["Reference","Direct, detail","Paired, detail"])):
            u=3+171*k
            cut=x[tag+"_"+mode+"_cut"][0]
            z=x[tag+"_"+mode]
            assert (z==cut).sum()==0
            sel=z>cut
            tp,fp=int((sel&gt).sum()),int((sel&~gt).sum())
            assert (tp,fp)==stats[row][k]
            box=gridcolor(gt,FN,bg)
            box[sel&~gt]=pixels(FP)
            box[sel&gt]=pixels(TP)
            p.panel(v+25,"abcdef"[3*row+k],label,u,156,11.75)
            p.gridmap(gridcolor(gt,"#FBFDFA",bg) if k==0 else box[local],u,v+38,156,edge=RULE)
            if k==0:
                t=156/256
                p.high(u+cc*t,v+38+rr*t,side*t,side*t)
                aa,bb=tp,fp
            else:
                aa,bb=(sel[local]&gt[local]).sum(),(sel[local]&~gt[local]).sum()
            p.center(u+78,v+207,f"{gt[local].sum():,} crack pixels in box" if k==0 else f"TP {aa:,}     FP {bb:,}",11.3,INK)
            summary[tag+"_"+mode]=dict(threshold=float(cut),tp=tp,fp=fp,label=int(gt.sum()),in_box=int(gt[local].sum()),crop=[int(cc),int(rr),side],visible=[int(aa),int(bb)])
    p.line(3,471,501,471,RULE,.58)
    for u,c,txt in [(23,TP,"Detected crack (TP)"),(200,FN,"Missed crack"),(346,FP,"False alarm (FP)")]:
        p.swatch(u,486,c,txt,11.3)
    p.finish()
    (A/"history.json").write_text(json.dumps(summary,indent=1))
if __name__=="__main__":compare()
