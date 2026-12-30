"""Actual CiF photographs, annotations, selected cells and archived inspection counts."""
from plates import *
sys.path.insert(0,str(B/'rep'))
from workload_cases import select
def highlight(p,x,y,w,h):
    p.rect(x,y,w,h,None,DARK,1.85)
    p.rect(x,y,w,h,None,CROP,1.05)
def showmap(p,ref,hist,codes,x,y,L):
    # Use the observed grid incidence for selection. The native reference is
    # resampled as a display mask only. All counts derive from the original.
    h,w=ref.shape
    a=Image.fromarray(ref.astype('uint8')*255)
    ar=np.array(a.resize((672,672),Image.Resampling.BOX),dtype='float32')/255
    ar=(ar>0).astype('float32')
    col0=pixels(DARK);col1=pixels(WHITE)
    mask=np.rint(ar[:,:,None]*col1+(1.-ar[:,:,None])*col0).astype('uint8')
    p.img(mask,x,y,L,sample='mask')
    q=L/16
    for j in range(1,16):
        p.line(x+j*q,y,x+j*q,y+L,'#465761',.16)
        p.line(x,y+j*q,x+L,y+j*q,'#465761',.16)
    for k in codes:
        a,b=divmod(k,16)
        hit=hist[k]>0;xx=x+b*q;yy=y+a*q
        if hit:
            p.rect(xx+.38,yy+.38,q-.76,q-.76,None,CROP,.94)
            p.circle(xx+q/2,yy+q/2,1.45,CROP,DARK,.32)
        else:p.rect(xx+.36,yy+.36,q-.72,q-.72,None,'#89C0D3',.73)
def case(p,r,y,letter):
    idx=r['index']
    with np.load(B/'cases/workload'/f'{idx}.npz')as v:ori=v['rgb'];ref=v['ref']
    with np.load(B/'rep/stream/cracktree260_0_H.npz')as v:hist=v['truth'][idx].ravel()
    gain=r['group']=='gained'
    union=sorted(set(r['pool']+r['quota']))
    best=max(union,key=lambda k:hist[k]);a,b=divmod(best,16)
    h,w=ref.shape;xs=np.arange(17)*w//16;ys=np.arange(17)*h//16
    # The close-up spans exactly 3 by 3 grid cells around the selected cell.
    assert 0<a<15 and 0<b<15
    x0,x1=xs[b-1],xs[b+2];y0,y1=ys[a-1],ys[a+2]
    patch=ori[y0:y1,x0:x1]
    p.panel(y,letter,'Reached only with five checks per photograph'if gain else'Reached only with pooled checks',
            'CiF '+r['uid'].split('/')[1]+'    ·    median label area among '+str(r['size'])+' photographs')
    cx=[64,191,311,439]
    top=y+33;side=104
    for c,label in zip(cx,['Photograph','Pooled checks','Five per photo','Detail of a hit']):
        p.center(c,y+23,label,8.95,INK,True)
    xx,yy,ww,hh=p.img(ori,2,top,124,side,frame=RULE)
    highlight(p,xx+x0*ww/w,yy+y0*hh/h,(x1-x0)*ww/w,(y1-y0)*hh/h)
    xx,yy,ww,hh=p.img(patch,378,top,122,side,frame=RULE)
    highlight(p,xx+(xs[b]-x0)*ww/(x1-x0),yy+(ys[a]-y0)*hh/(y1-y0),(xs[b+1]-xs[b])*ww/(x1-x0),(ys[a+1]-ys[a])*hh/(y1-y0))
    for j,method in enumerate(['pool','quota']):
        c=cx[j+1];n=len(r[method]);hit=sum(hist[i]>0 for i in r[method])
        showmap(p,ref,hist,r[method],c-side/2,top,side)
        p.center(c,y+147,str(n)+' checks  ·  '+str(hit)+' hits',8.65,TEAL if hit else MID,True)
        value=r[method+'_pixels']
        assert value==sum(int(hist[k])for k in r[method])
        p.center(c,y+159,f'{value:,} labeled pixels',8.25,MID)
    p.center(cx[0],y+147,f"{r['positive_pixels']:,} labeled pixels",8.45,INK,True)
    p.center(cx[0],y+159,f'{w:,} × {h:,} pixels',8.2,MID)
    p.center(cx[3],y+147,f'Row {a+1}, column {b+1}',8.5,INK,True)
    p.center(cx[3],y+159,f'{hist[best]:,} labeled pixels',8.25,MID)
def analysis(p):
    p.panel(384,'c','Equal workload on 1,324 further photographs','6,620 checks per model    ·    55 batches')
    p.line(38,406,57,406,NAVY,.85);p.mark(47.5,406,2.45,NAVY,'o')
    p.text(62,406,'Pooled within batch',8.45,INK)
    p.line(158,406,177,406,TEAL,.85);p.mark(167.5,406,2.15,TEAL,'s')
    p.text(183,406,'Five per photograph',8.45,INK)
    p.line(281,406,300,406,PLUM,1.0,[2,1.2]);p.text(306,406,'Five uniform draws per photograph',8.4,INK)
    for x,hi,lo,metrics,ticks,label in [(65,60,20,'reach',[20,30,40,50,60],'Positive photographs reached (%)'),
                                        (292,2.4,.6,'capture',[.6,1.2,1.8,2.4],'Labeled pixels captured (%)')]:
        length=157
        loc=lambda a:x+length*(a-lo)/(hi-lo)
        chance=100*float(find('E',q='5',method='per_H')['random_reach'])if metrics=='reach'else 100*5/256
        p.center(x+98,424,label,9.3,INK,True)
        for u in ticks:
            t=loc(u);p.line(t,441,t,542,SOFT,.55)
            p.center(t,551,f'{u:g}',8.15,MID)
        t=loc(chance)
        p.line(t,441,t,542,PLUM,.9,[2,2])
        p.center(t,435,num(chance,2),8.1,PLUM,True)
        for j,(code,title) in enumerate([('H','Hard'),('v6_unlinked','Insert'),('v6','Paired')]):
            y=457+j*34
            if metrics=='reach':p.text(5,y,title,9.0,INK,True)
            if j:p.line(x-1,y-17,x+199,y-17,SOFT,.5)
            for m,yy,c,kind in [(code,y-6,NAVY,'o'),('per_'+code,y+6,TEAL,'s')]:
                row=find('E','intervals',q='5',method=m,metric=metrics)
                val,l,h=[100*float(row[k])for k in ['estimate','lo95','hi95']]
                assert lo<l<val<h<hi
                p.line(loc(l),yy,loc(h),yy,c,1.1)
                for v in [loc(l),loc(h)]:p.line(v,yy-2.3,v,yy+2.3,c,.85)
                p.mark(loc(val),yy,2.35,c,kind)
                p.right(x+194,yy,num(val),8.5,c,True)
    p.line(1,563,503,563,MAJOR,.59)
    p.text(2,575,'Intervals resample batches (95%). Dashed lines show the expected value under uniform selection.',8.45,MID)
def make():
    rec=select()
    assert rec==read(R/'workload_cases.json')
    p=Plate(6,584,'Where a fixed number of checks goes in a crack survey',photo=True)
    case(p,rec[0],8,'a');case(p,rec[1],186,'b')
    p.rect(3,355,14,11,DARK)
    p.line(6,363,14,358,WHITE,1.24)
    p.text(22,360,'Label trace',8.25,INK)
    p.rect(94,355,11,11,DARK);p.rect(95,356,9,9,None,'#89C0D3',.77)
    p.text(110,360,'Checked cell',8.25,INK)
    p.rect(182,355,11,11,DARK);p.rect(183,356,9,9,None,CROP,1);p.circle(187.5,360.5,1.55,CROP)
    p.text(198,360,'Hit',8.25,INK)
    p.right(502,360,'Normalized grid    ·    Hard, CrackTree260, first run',8.35,MID)
    analysis(p)
    p.finish()
if __name__=='__main__':make()
