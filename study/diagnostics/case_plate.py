"""Whole-photograph comparisons and a deterministic inset for actual binary changes."""
from plates import *
ADDED='#50F0CC'
REMOVED='#FF7398'
COMMON='#566975'
def colors(ref,x=None):
    on=(ref&7)>0
    pic=np.empty(on.shape+(3,),np.uint8)
    pic[:]=pixels(DARK)
    if x is None:pic[on]=pixels(RICHTP)
    else:
        pic[on&x]=pixels(RICHTP)
        pic[~on&x]=pixels(RICHFP)
        pic[on&~x]=pixels(RICHFN)
    pic[ref>=8]=pixels(LIGHT)
    return pic
def frame(p,x,y,w,h,col):
    p.rect(x,y,w,h,None,DARK,1.8)
    p.rect(x,y,w,h,None,col,1.05)
def change_window(u,v,n=64):
    """All origins, first row-major maximum. The labels never enter this selection."""
    assert u.shape==v.shape==(608,608) and u.dtype==v.dtype==np.dtype('bool')
    change=(u!=v)
    t=np.pad(change.astype(np.int64).cumsum(0).cumsum(1),((1,0),(1,0)))
    cnt=t[n:,n:]-t[:-n,n:]-t[n:,:-n]+t[:-n,:-n]
    y,x=map(int,np.unravel_index(cnt.argmax(),cnt.shape))
    sl=np.s_[y:y+n,x:x+n]
    code=(u[sl].astype(np.uint8)+2*v[sl].astype(np.uint8))
    added,removed=[int(np.count_nonzero(code==k))for k in (2,1)]
    assert added+removed==cnt.max()
    return x,y,code,added,removed
def draw_change(p,x,y,side,code):
    """Integer cell boundaries in PDF vector coordinates, with no smoothing or dilation."""
    assert code.shape==(64,64)
    p.rect(x,y,side,side,DARK)
    k=side/len(code)
    for col,idx in ((COMMON,3),(ADDED,2),(REMOVED,1)):
        path=p.c.beginPath()
        active=False
        for y0,line in enumerate(code==idx):
            for i,j in np.flatnonzero(np.diff(np.r_[False,line,False])).reshape(-1,2):
                path.rect(x+k*int(i),p.h-y-k*(y0+1),k*int(j-i),k)
                active=True
        if active:
            p.c.saveState()
            p.c.setFillColor(HexColor(col))
            p.c.drawPath(path,fill=1,stroke=0)
            p.c.restoreState()
def key(p,x,y,fill,label):
    p.rect(x,y-5,14,10,DARK)
    if fill==CROP:p.rect(x+3,y-3,8,6,None,fill,.95)
    else:p.rect(x+2,y-3,10,6,fill)
    p.text(x+18,y,label,8.4,INK)
def caseplate(n=4):
    cases=read(R/'cases.json');win=read(R/'regions.json');disc=read(R/'case_check.json')
    titles=['Higher Dice than Hard','Lower Dice than Hard','Low Dice on mixed crack labels','Alarms with no crack label']
    p=Plate(n,563,'Crack segmentation and changed predictions on four annotated CiF photographs',photo=True)
    side=68
    xx=[1,72,144,216,288,360,435]
    cx=[x+side*.5 for x in xx]
    p.line(1,2,503,2,INK,1.15)
    for j,(u,v)in enumerate([('Photograph','CiF identifier'),('Detail','608 × 608 px'),('Reference','Label mask'),('Hard','Negatives'),('Insert','No pairing'),('Paired','Pixel pairing'),('Changes','64 × 64 px')]):
        t=[INK,INK,INK,NAVY,PLUM,TEAL,INK][j]
        p.center(cx[j],13,u,9.5,t,True,67)
        p.center(cx[j],25,v,8.15,MID,False,67)
    p.line(1,34,503,34,MAJOR,.72)
    p.line(431.5,7,431.5,30,MAJOR,.55)
    for ix,(k,d,e)in enumerate(zip(cases,win,disc,strict=True)):
        assert k['uid']==d['uid']==e['uid']
        with np.load(B/'cases/checked'/('%03d.npz'%k['zero_index']))as f:
            rgb,ref,masks=f['rgb'],f['ref'],f['p']
        z=d['window'];y,x=z['y'],z['x']
        s=np.s_[y:y+z['height'],x:x+z['width']]
        assert not (ref[s]>=8).any()
        qx,qy,code,added,removed=change_window(masks[1][s],masks[2][s])
        y0=46+ix*115
        idd=k['uid'].split('/')[-1]
        fpc=k['fp'][2]-k['fp'][1];tpc=k['tp'][2]-k['tp'][1]
        assert fpc+tpc==e['after_pairing_added']-e['after_pairing_removed']
        note=f'Full image    Paired − Insert     {tpc:+,} TP     {fpc:+,} FP'.replace('+0 TP','0 TP').replace('-','−')
        p.text(2,y0,'('+chr(ix+97)+')',10.2,INK,True)
        p.text(19,y0,titles[ix],9.8,INK,True)
        p.right(501,y0,note,8.5,MID,False,limit=243)
        y1=y0+10
        px,py,pw,ph=p.img(rgb,xx[0],y1,side,side,frame=RULE)
        frame(p,px+pw*x/rgb.shape[1],py+ph*y/rgb.shape[0],pw*z['width']/rgb.shape[1],ph*z['height']/rgb.shape[0],CROP)
        p.img(rgb[s],xx[1],y1,side,frame=RULE)
        factor=side/z['width']
        frame(p,xx[1]+qx*factor,y1+qy*factor,64*factor,64*factor,CROP)
        p.img(colors(ref[s]),xx[2],y1,side,sample='data')
        for j,u in enumerate(masks):
            p.img(colors(ref[s],u[s]),xx[j+3],y1,side,sample='data')
        draw_change(p,xx[6],y1,side,code)
        print('Change inset',idd,'at (x, y)',qx+x,qy+y,'added and removed',added,removed)
        my=y1+10+side
        p.center(cx[0],my,'CiF '+idd,8.75,INK,True)
        p.center(cx[1],my,'Full image',8.25,MID)
        p.center(cx[2],my,'Dice' if ix<3 else 'FP pixels',8.55,INK,True)
        for j in range(3):
            v=f"{k['dice'][j]:.4f}" if ix<3 else f"{k['fp'][j]:,}"
            p.center(cx[j+3],my,v,9.1,[NAVY,PLUM,TEAL][j],True)
        p.line(431.5,y1,431.5,my+5,MAJOR,.5)
        p.center(cx[6],my,f'+{added}   −{removed}',8.65,INK,True)
        p.line(1,y0+102,503,y0+102,MAJOR if ix==3 else RULE,.8 if ix==3 else .6)
    for x,fill,label in [(2,RICHTP,'True positive (TP)'),(115,RICHFN,'Missed crack'),(210,RICHFP,'False positive (FP)'),(322,DARK,'True negative'),(420,CROP,'Zoom areas')]:
        key(p,x,507,fill,label)
    p.text(2,524,'Changes',8.55,INK,True)
    for x,fill,label in [(54,ADDED,'Added by Paired (+)'),(180,REMOVED,'Removed by Paired (−)'),(316,COMMON,'Positive in both Insert and Paired')]:
        key(p,x,524,fill,label)
    p.text(2,541,'The last column enlarges the 64 × 64 area with the most changed predictions in each detail. Counts below it refer to that area.',8.14,MID,limit=500)
    p.text(2,555,'All three models used the same source threshold of 0.10. Dice, false positives and net differences use the whole photograph.',8.14,MID,limit=500)
    p.finish()
if __name__=='__main__':caseplate()
