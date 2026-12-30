"""Fixed-budget attribution. Every plotted number comes from a study record."""
from plates import *
from transfer_plate import D,tnames,axis,ci
def edits(p):
    p.panel(8,'a','What changed in the second pass?','Recall at 1% false-positive rate    ·    20 transfers')
    mat=rows(ORIG/'edit/macro.csv')
    r={(m['branch'],m['arm']):float(m['r1'])*100 for m in mat}
    for x,z in [(5,'Second image'),(82,'Label'),(139,'Links')]:p.text(x,36,z,8.6,INK,True)
    for j,(key,c) in enumerate([('A',TEAL),('B',NAVY)]):
        off=174+167*j
        p.center(off+77,25,('Real-only' if j==0 else 'Archived')+' start',9.05,c,True)
        p.line(off+1,33,off+156,33,RULE,.5)
        p.center(off+16,43,'R1 (%)',8.25,MID)
        p.center(off+99,43,'vs. repeat (points)',8.25,MID)
    p.rect(1,52,502,18,GREY)
    p.line(1,89.5,503,89.5,SOFT,.55)
    p.line(1,108.5,503,108.5,SOFT,.55)
    p.line(1,127.5,503,127.5,SOFT,.55)
    for i,(arm,img,label,links)in enumerate([('repeat','Repeated','Zero','No'),('image_only','Altered','Zero','No'),('label_only','Repeated','Core','No'),('v6_unlinked','Altered','Core','No'),('v6','Altered','Core','Yes')]):
        y=61+19*i
        for x,z in [(5,img),(82,label),(139,links)]:p.text(x,y,z,8.55,INK,False)
        for j,(key,c)in enumerate([('A',TEAL),('B',NAVY)]):
            off=174+167*j
            v=r[key,arm]
            d=v-r[key,'repeat']
            p.right(off+28,y,num(v,2),8.65,INK,True)
            xc=off+71
            if i==0:p.line(xc,55,xc,144,LIGHT,.75)
            if i:p.rect(min(xc,xc+9*d),y-3.35,9*abs(d),6.7,c)
            p.right(off+155,y,sign(d,2) if i else 'Ref.',8.55,c,True)
    p.line(1,147.5,503,147.5,MAJOR,.6)
    p.text(5,157,'Repeat uses the original image twice. Zero and Core specify the target on eligible pixels in the second pass.',8.3,MID)
def bank(p):
    p.panel(181,'b','Paired minus Hard by starting model','Same pair bank in each column    ·    R1 difference in points')
    q={(r['comb'],r['target']):100*float(r['r1'])for r in rows(ORIG/'mix/contrasts_target.csv') if r['first']=='v6'and r['second']=='H'}
    for m in ['AA','MA','AM','MM']:q[m,'mean']=np.mean([q[m,t]for t in D])
    p.text(5,203,'Starting model',8.5,INK,True)
    for x,s,c,sym in [(100,'Real images only',TEAL,'o'),(223,'Half synthetic images',PLUM,'d')]:
        p.mark(x,203,3.,c,sym);p.text(x+8,203,s,8.6,INK)
    p.text(5,231,'Target',8.45,MID,True)
    p.rect(1,322,502,18,GREY)
    for i,t in enumerate([*D,'mean']):
        p.text(5,246+i*17,tnames.get(t,'Mean'),8.5,INK,i==5)
    for j,(code,title)in enumerate([('A','Bank from real-only models'),('M','Bank from mixed models')]):
        off=83+213*j
        p.center(off+101,219,title,9.05,INK,True)
        sc=axis(p,off+33,off+166,238,340,[-10,-5,0,5,10,15],place='top',digits=0)
        for i,t in enumerate([*D,'mean']):
            y=246+i*17
            left=q['M'+code,t];right=q['A'+code,t]
            assert left<0<right
            p.line(sc(left),y,sc(right),y,MAJOR,1.4)
            p.mark(sc(left),y,2.8,PLUM,'d')
            p.mark(sc(right),y,3.,TEAL)
            p.right(off+20,y,sign(left),8.4,PLUM,i==5)
            p.right(off+199,y,sign(right),8.4,TEAL,i==5)
    p.line(1,340,503,340,MAJOR,.6)


def partners(p):
    p.panel(364,'c','Does the identity of the partner matter?','Paired minus comparator    ·    R1 difference in points')
    p.mark(8,388,3.,TEAL,'o');p.text(16,388,'Insert omits the penalty',8.6,INK)
    p.mark(157,388,3.,NAVY,'s');p.text(165,388,'Within retains the mean penalty over all within-image matches',8.6,INK)
    compare={}
    for s in 'ABCD':
        name={'C':'decision','D':'planned'}.get(s,'paired')
        [r]=[r for r in rows(ORIG/s/(name+'.csv'))if r['first']=='v6'and r['second']=='v6_unlinked' and r.get('slice','all')=='all']
        compare[s,0]=r
    for r in rows(B/'rep/report/correspondence.csv'):compare[r['series'],1]=r
    assert len(compare)==8
    p.text(5,409,'Setting',8.5,INK,True)
    p.right(90,409,'Level',8.3,INK,True)
    p.center(126,409,'Comparator',8.5,INK,True)
    p.right(500,409,'Estimate (interval)',8.45,INK,True)
    p.rect(1,477,502,59,GREY)
    p.line(1,418,503,418,MAJOR,.52)
    p.line(1,447,503,447,SOFT,.55)
    p.line(1,477,503,477,MAJOR,.52)
    p.line(1,506,503,506,SOFT,.55)
    p.line(1,536,503,536,MAJOR,.52)
    ticks=[-.1,-.05,0,.05,.1,.15,.2]
    sc=axis(p,175,385,418,536,ticks,place='top',digits=2)
    for i,(s,t)in enumerate(zip('ABCD',['Real-only','Archived','CiF','DeepCrack'])):
        y=433+29.5*i
        p.text(5,y,t,8.65,INK,True)
        suff='95'if i<2 else'99';p.right(90,y,suff+'%',8.3,MID)
        for j,(nm,c,sym)in enumerate([('Insert',TEAL,'o'),('Within',NAVY,'s')]):
            yy=y+(-6.3 if j==0 else 6.3)
            p.text(113,yy,nm,8.45,c,True)
            z=compare[s,j]
            lo,hi=[float(z[k+suff])*100 for k in ('lo','hi')]
            assert ticks[0]<=lo<hi<=ticks[-1]
            v=ci(p,sc,yy,z,c,sym,2.55,1.24,2.5,suff=suff,edge=None)
            digits=4 if abs(v)<.005 else 3
            est=sign(v,digits)
            p.right(423,yy,est,8.28,c,True)
            p.right(500,yy,'('+num(lo,digits)+', '+num(hi,digits)+')',8.25,INK)
    p.text(5,550,'Historical intervals use parent groups. CiF and DeepCrack use photographs and filename families, respectively.',8.2,MID)
    p.text(5,563,'Real-only and Archived use the same 20 transfers as (a). All comparisons with Within are exploratory.',8.2,MID)
def figure():
    p=Plate(3,572,'Effects of the edit, training history and score correspondence on recall')
    edits(p);bank(p);partners(p);p.finish()
if __name__=='__main__':figure()
