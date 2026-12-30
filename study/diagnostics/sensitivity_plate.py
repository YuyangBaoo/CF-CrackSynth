"""Post hoc checks of image padding in adaptation and calibration on source validation."""
from plates import *
from transfer_plate import D,tnames,axis
from method_plate import mask,map256
F=B/'rep'/'report'
def geometry(p):
    row,eligible,b,summary=training_display(15)
    raw=np.load(B/'cases/15/original.npy',allow_pickle=False)
    h,w=raw.shape[:2]
    assert (h,w)==(490,653) and row['background_id']=='cif/5986'
    assert hashlib.sha256(str((w,h)).encode()+raw.tobytes()).hexdigest()==row['pixel_sha256']
    full=np.pad(raw,((0,1024-h),(0,1024-w),(0,0)),mode='edge')
    assert np.array_equal(np.asarray(Image.fromarray(full).resize((256,256),Image.Resampling.BILINEAR)),b)
    g=np.arange(256)*4+2
    inside=np.outer(g<h,g<w)
    t=summary['totals']
    assert t['core']==summary['outside_core']==292 and t['support']==summary['outside_support']==1420
    x1,y1,x2,y2=summary['box']
    assert 4*x1+2>w and 4*y1+2>h and not inside[y1:y2+1,x1:x2+1].any()
    p.panel(8,'a','Where did the synthetic crack land?','CiF 5986    ·    CrackTree260    ·    pair 15 of 64')
    def bounds(x,y,L):
        p.rect(x,y,L*w/1024,L*h/1024,None,DARK,1.95)
        p.rect(x,y,L*w/1024,L*h/1024,None,CROP,1.04)
        m=L/256
        r=(x+m*x1,y+m*y1,m*(x2-x1+1),m*(y2-y1+1))
        p.rect(*r,None,WHITE,2.05)
        p.rect(*r,None,HOT,1.12)
    for c,title in [(76,'Original photograph'),(229,'Replicated edges'),(361,'Teacher screen'),(464,'In padding')]:
        p.center(c,32,title,8.95,INK,True)
    p.img(raw,2,44,148,frame=MID)
    p.center(76,168,'653 × 490 pixels',8.35,MID)
    p.arrow(154,100,168,100,MID,.9)
    p.img(full,173,44,112,frame=RULE)
    bounds(173,44,112)
    p.center(229,168,'1,024 × 1,024 window',8.35,MID)
    p.arrow(289,100,301,100,MID,.9)
    colors=mask(inside,'#A8CCD4','#E3E8EA')
    colors[~eligible]=pixels(DARK)
    map256(p,colors,305,44,112)
    bounds(305,44,112)
    p.center(361,168,'256 × 256 training grid',8.35,MID)
    for j,(v,lbl) in enumerate([(f"{t['core']} / {t['core']}",'Core pixels'),(f"{t['support']:,} / {t['support']:,}",'Support pixels')]):
        y=60+j*42
        p.center(464,y,v,10.15,HOT,True,77)
        p.center(464,y+13,lbl,8.2,INK)
        p.line(428,y+25,500,y+25,MAJOR,.56)
    p.center(464,144,f'{x2-x1+1} × {y2-y1+1}',10.25,INK,True)
    p.center(464,157,'Core box (px)',8.2,MID)
    p.line(1,180,503,180,SOFT,.6)
    for x,c,lg in [(3,CROP,'Photo extent'),(89,DARK,'Excluded'),(161,'#A8CCD4','Eligible in photo'),(264,'#E3E8EA','Eligible in padding'),(383,HOT,'Box enclosing core')]:
        if x==3:
            p.rect(x,189,10,7,None,DARK,2.1);p.rect(x,189,10,7,None,c,1.05)
        elif x==383:p.rect(x,189,10,7,None,c,1.16)
        else:p.rect(x,189,9,7,c,MID,.55)
        p.text(x+15,192.4,lg,8.35,MID)
def audit(p):
    p.panel(216,'b','Changing how training uses padding','480 unchanged test photographs    ·    three runs per source')
    axes=[(227,'Original',NAVY,'o'),(304,'Mask padding',TEAL,'s'),(407,'Omit small photos',PLUM,'d')]
    for x,s,c,k in axes:
        p.mark(x,238,2.85,c,k)
        p.text(x+8,238,s,8.4,INK)
    p.text(4,238,'Training pairs',9.1,INK,True)
    p.text(5,257,'Source',8.45,INK,True)
    p.right(114,257,'Padded',8.35,INK,True)
    p.right(159,257,'Any',8.35,INK,True)
    p.right(195,257,'All',8.35,INK,True)
    for x,s,c,k in axes:p.center(x+9 if x==227 else x-19 if x==304 else x-73,257,{'o':'Original','s':'Mask','d':'Omit'}[k],8.3,c,True)
    p.center(430,257,'Paired − Hard in R1 (points)',8.55,INK,True)
    p.line(1,266,503,266,MAJOR,.56)
    bank=rows(R/'external_pairs.csv')
    raw={}
    for s in D:
        [x,y]=[float(find('C','source',source=s,arm=k)['r1'])*100 for k in ('v6','H')]
        orig=x-y
        padded=sum(r['bank']=='C/'+s and min(int(r['w']),int(r['h']))<1024 for r in bank)
        changes=[orig,None,None]
        nums=[padded,None,None]
        [data]=[r for r in rows(F/'padded_sources.csv')if r['source']==s]
        assert int(data['padded'])==padded and int(data['pairs'])==64
        nums[1:]=int(data['affected']),int(data['all_outside'])
        for j,(file,tag)in enumerate([('masked','masked'),('padded','restricted')],1):
            [v]=[r for r in rows(F/(file+'_by_source.csv')) if r['source']==s and r['first']=='v6' and r['second']=='H']
            assert abs(100*float(v['original'])-orig)<1.e-8
            changes[j]=100*float(v[tag])
        raw[s]=[nums,changes]
    def collapse(i,fn):
        return [fn([raw[s][i][k]for s in D]) for k in range(3)]
    raw['all']=[collapse(0,sum),collapse(1,np.mean)]
    assert raw['all'][0][0]==49
    p.rect(1,363,502,19,GREY)
    bound=max(abs(m)for u,v in raw.values()for m in v if m is not None)
    step=next(a for a in [.20,.25,.30,.40,.5,.75,1.,1.25,1.5,2.]if 2*a>bound+.015)
    sc=axis(p,366,491,266,382,[-step*2,-step,0,step,2*step],digits=2)
    for i,s in enumerate([*D,'all']):
        y=276+19.2*i
        mix=s=='all'
        nums,diff=raw[s]
        p.text(5,y,tnames.get(s,'Overall'),8.6,INK,mix)
        for j,(x,val)in enumerate(zip([114,159,195],nums)):
            text=str(val) if j else str(val)+' / '+('320'if mix else '64')
            p.right(x,y,text,8.55,INK,mix)
        for j,(v,(_,label,c,shape))in enumerate(zip(diff,axes)):
            p.right(250+j*49,y,sign(v,3),8.35,c,mix)
            p.mark(sc(v),y+(j-1)*5.1,2.22,c,shape)
        if i<4:p.line(1,y+9.6,503,y+9.6,SOFT,.38)
    p.line(1,382,503,382,MAJOR,.62)
    p.text(4,404,'Any and All count pairs with some or all core pixels in padding. Mask changes only the loss sites. Omit rebuilds the bank.',8.12,MID,limit=496)


def paired_inset(p):
    # Descriptive intervals reusing the same photograph draws for all 15 fits.
    normal=rows(F/'masked_by_source.csv')
    leave=rows(F/'masked_omissions.csv')
    def select(src,**extra):
        [row]=[z for z in src if z['first']=='v6' and z['second']=='v6_unlinked'
               and all(z[k]==v for k,v in extra.items())]
        return row
    allfits=select(normal,source='all')
    om=select(leave,omitted='cracktree260')
    assert int(allfits['n'])==15 and int(om['n'])==12
    p.line(1,413,503,413,MAJOR,.6)
    p.text(4,424,'Paired − Insert in R1 (points)',8.75,INK,True)
    p.right(500,424,'Estimate (post hoc 95% interval)',8.35,INK,True)
    p.rect(1,459.8,502,12.2,GREY)
    sc=axis(p,166,345,432,483,[-.012,-.008,-.004,0,.004,.008],place='top',digits=3)
    for j,(label,rec,key,color,shape) in enumerate([
            ('Original',allfits,'original',NAVY,'o'),
            ('Mask padding',allfits,'masked',TEAL,'s'),
            ('Mask minus original',allfits,'change',INK,'d'),
            ('Mask without CrackTree260',om,'masked',TEAL,'s')]):
        y=438+j*12.65
        lo,v,hi=[100*float(rec[k])for k in (key+'_lo95',key,key+'_hi95')]
        assert -.012<lo<v<hi<.008
        p.text(4,y,label,8.37,color,j==2,limit=149)
        p.line(sc(lo),y,sc(hi),y,color,1.08)
        for v0 in [lo,hi]:p.line(sc(v0),y-2.1,sc(v0),y+2.1,color,.81)
        p.mark(sc(v),y,2.58,color,shape,WHITE,.4)
        p.right(409,y,sign(v,4),8.4,color,True)
        p.right(500,y,'('+num(lo,4)+', '+num(hi,4)+')',8.35,INK)
def policy(p):
    p.panel(427,'c','How much comes from the cutoff?','Paired minus comparator    ·    percentage points')
    for x,t in [(3,'Contrast'),(113,'Outcome')]:p.text(x,452,t,8.45,INK,True)
    for x,t,c in [(339,'Scores',TEAL),(389,'Cutoff',PLUM),(447,'Total',INK),(500,'At 0.50',NAVY)]:
        p.right(x,452,t,8.45,c,True)
    p.line(1,462,503,462,MAJOR,.55)
    p.rect(1,502,502,40,GREY)
    data=rows(F/'threshold.csv')
    seq=[]
    for j,(ref,txt)in enumerate([('H','Hard'),('v6_unlinked','Insert')]):
        p.text(4,482+40*j,'Paired − '+txt,8.65,INK,True)
        for k,(metric,title)in enumerate([('r','Recall'),('fpr','Pixel FPR')]):
            y=472+20*k+40*j
            p.text(113,y,title,8.48,INK)
            orig=100*(float(find('C',arm='v6')[metric])-float(find('C',arm=ref)[metric]))
            if data:
                [r]=[r for r in data if (r['first'],r['second'],r['metric'])==('v6',ref,metric)]
                assert abs(orig-100*float(r['observed']))<1e-9 and int(r['n'])==15
                x0,x1,half=[100*float(r[key])for key in ('score','cutoff','common_half')]
                assert abs(x0+x1-orig)<1.e-8
            else:x0=x1=half=None
            seq.append((y,x0,x1,orig,half))
    vals=[v for r in seq for v in r[1:3]if v is not None]+[0]
    a=max(abs(m)for m in vals)
    step=next(s for s in [.2,.25,.3,.4,.5,.75,1.,1.5,2.,2.5,3.,5.,10.]if 2*s>a+.025)
    sc=axis(p,180,293,462,542,[-2*step,-step,0,step,2*step],place='top',digits=2)
    for y,x0,x1,orig,half in seq:
        for k,(x,v,c)in enumerate([(339,x0,TEAL),(389,x1,PLUM),(447,orig,INK),(500,half,NAVY)]):
            p.right(x,y,sign(v,3),8.6,c,k==2)
            if k<2:
                p.rect(min(sc(0),sc(v)),y-6.7+k*7.5,abs(sc(0)-sc(v)),5.9,c)
    p.line(1,542,503,542,MAJOR,.62)
    for y,c,t,x in [(555,TEAL,'Score component',4),(555,PLUM,'Cutoff component',118)]:
        p.rect(x,y-2.9,12,5.8,c)
        p.text(x+17,y,t,8.35,MID)
    p.text(232,555,'Both contributions average over the two orders of change.',8.27,MID)
    p.text(4,570,'Total uses the source-selected thresholds. The last column holds both thresholds at 0.50. FPR = false-positive rate.',8.22,MID)
def figure():
    p=Plate(5,645,'Padding in adaptation and threshold effects on the first CiF sample',photo=True)
    geometry(p);audit(p);paired_inset(p)
    nw=len(p.words)
    p.c.saveState();p.c.translate(0,-64)
    policy(p)
    p.c.restoreState()
    p.words[nw:]=[(s,x,y+64,w,a,b) for s,x,y,w,a,b in p.words[nw:]]
    p.finish()
if __name__=='__main__':figure()
