"""Historical estimates, with separate scales for training and pairing contrasts."""
from plates import *
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
targets=['Tree260','C500','LS315','CFD','S2DS']
tshort=dict(zip(D,targets))
tnames=dict(zip(D,['CrackTree260','CRACK500','CrackLS315','CFD','S2DS']))
uv=('H','v6_unlinked','v6')
def linear(x0,x1,lo,hi):
    def func(x):return x0+(x-lo)/(hi-lo)*(x1-x0)
    return func
def axis(p,x0,x1,y0,y1,ticks,place='bottom',digits=1,fmt=None,line=True):
    loc=linear(x0,x1,ticks[0],ticks[-1])
    for v in ticks:
        x=loc(v)
        if line:p.line(x,y0,x,y1,MID if v==0 else SOFT,.66 if v==0 else .43,[2.6,2.5]if v==0 else None)
        y=y0-8 if place=='top' else y1+8
        label=(fmt(v) if fmt else ('0' if not v else num(v,digits)))
        p.center(x,y,label,8.05,MID)
    return loc
def ci(p,scale,y,r,color=TEAL,shape='o',r0=2.,sw=.85,cap=1.9,key='estimate',suff='95',d=100,edge=WHITE):
    v,l,h=[d*float(r[k])for k in (key,'lo'+suff,'hi'+suff)]
    x=scale(v);xl=scale(l);xh=scale(h)
    p.line(xl,y,xh,y,color,sw)
    for f in [xl,xh]:p.line(f,y-cap,f,y+cap,color,sw*.78)
    p.mark(x,y,r0,color,shape,edge,.4)
    return v
def figure(n=2):
    p=Plate(n,573,'Recall at 1% false-positive rate in each of the 20 real-only transfers')
    q={(r['source'],r['target'],r['arm']):float(r['r1'])*100 for r in rows(ORIG/'A/direction.csv')}
    stats={(r['slice'],r['name'],r['second']):r for r in rows(ORIG/'A/paired.csv')if r['first']=='v6'}
    methods={r['arm']:r for r in rows(ORIG/'A/macro.csv')}
    p.panel(8,'a','Recall at a 1% pixel false-positive rate','Real-only starts    ·    20 transfers    ·    three runs each')
    xnum=[101,138,175]
    for x,label,col in zip(xnum,['Hard','Insert','Paired'],[NAVY,PLUM,TEAL]):p.center(x,39,label,8.6,col,True)
    for x,label in [(20,'Target'),(62,'Source')]:p.center(x,39,label,8.5,INK,True)
    p.line(84,30.3,191,30.3,RULE,.48)
    p.center(138,24,'Recall (%)',8.25,MID)
    for x,s,c in [(267,'Paired − Hard',NAVY),(423.5,'Paired − Insert',TEAL)]:
        p.center(x,26,s,9.2,c,True)
        p.center(x,39,'Percentage points',8.1,MID)
    p.line(1,48,503,48,MAJOR,.72)
    specs=[(201,303,344,[-8,0,8,16,24,32],NAVY,'o','H',2),(359,461,503,[-.4,-.2,0,.2,.4,.6],TEAL,'s','v6_unlinked',3)]
    highlights=[]
    ybot=355
    for block,t in enumerate(D):
        y0=49+block*56.3
        if block%2==0:p.rect(1,y0,502,56.3,GREY)
        p.rect(1,y0+1.7,38,52.9,BLUE if block%2==0 else '#F0F4F7')
        p.center(20,y0+28,tshort[t],8.45,INK,True,37)
        if block:p.line(1,y0,503,y0,RULE,.4)
        for j,s in enumerate([x for x in D if x!=t]):
            y=y0+7.4+j*13.89
            p.center(62,y,tshort[s],8.3,MID)
            for x,m in zip(xnum,uv):p.right(x+11.3,y,num(q[s,t,m],2),8.3,INK if m!='v6' else TEAL,False)
            highlights.append((s,t,y))
    p.rect(1,330.8,502,ybot-331,PALE)
    p.text(7,342.7,'Mean',9,INK,True)
    for x,m in zip(xnum,uv):p.right(x+11.3,342.7,num(100*float(methods[m]['r1']),2),8.8,TEAL if m=='v6' else INK,True)
    p.line(1,330.6,503,330.6,MAJOR,.7)
    p.line(1,ybot,503,ybot,MAJOR,.7)
    for x in [82,193.5,350.4]:p.line(x,49,x,ybot,RULE,.45)
    for x0,x1,xt,ticks,col,shape,m,d in specs:
        scale=axis(p,x0,x1,49,ybot,ticks,digits=0 if m=='H'else 1)
        for s,t,y in highlights:
            z=stats['direction',s+'_to_'+t,m]
            assert ticks[0]<=100*float(z['lo95']) and 100*float(z['hi95'])<=ticks[-1]
            v=ci(p,scale,y,z,col,shape,2.25,.92,2.25)
            assert abs(q[s,t,'v6']-q[s,t,m]-v)<1.e-9
            label=sign(v,d)
            if round(v,d)==0:label='0.'+'0'*d
            p.right(xt,y,label,8.35,INK if v>=0 else HOT,False,34)
        v=ci(p,scale,342.7,stats['all','all',m],col,'d',3,1.3,3)
        p.right(xt,342.7,sign(v,3),8.9,col,True,36)
    p.panel(389,'b','Sensitivity to one omitted dataset','Each estimate retains 16 transfers')
    for j,(x0,x1,lbl) in enumerate([(87,265,'Paired − Hard'),(312,494,'Paired − Insert')]):
        cc=[NAVY,TEAL][j];m=['H','v6_unlinked'][j]
        p.center((x0+x1)/2,408,lbl+' (points)',8.9,cc,True)
        ticks=[[0,2,4,6,8],[-.03,0,.03,.06,.09,.12,.15]][j]
        scale=axis(p,x0,x1,419,527,ticks,digits=2 if j else 0)
        base=100*float(stats['all','all',m]['estimate'])
        p.line(scale(base),419,scale(base),527,cc,.82,[1.35,1.65])
        for row,k in enumerate(D):
            y=430+row*21.4
            if not j:
                p.text(3,y,tnames[k],8.5,INK,False)
                if row:p.line(2,y-10.7,502,y-10.7,SOFT,.46)
            for ix,(cat,cl,sym)in enumerate([('without_source',cc,'o'),('without_target',HOT,'d')]):
                r=stats[cat,k,m]
                assert ticks[0]<=100*float(r['lo95'])and 100*float(r['hi95'])<=ticks[-1],(cat,k,r)
                ci(p,scale,y-3.45+ix*6.9,r,cl,sym,2.15,.87,1.85)
    p.line(2,547,502,547,MAJOR,.65)
    p.mark(7,560,2.55,INK,'o');p.text(15,560,'Omit as source',8.35,INK)
    p.mark(103,560,2.5,HOT,'d');p.text(111,560,'Omit as target',8.35,INK)
    p.line(196,560,214,560,TEAL,.9,[1.3,1.65]);p.text(220,560,'All transfers',8.35,INK)
    p.line(294,560,313,560,MID,.85)
    for k in (294,313):p.line(k,557,k,563,MID,.85)
    p.text(319,560,'Paired 95% interval',8.35,INK)
    p.right(501,560,'Different scales',8.35,MID,True)
    p.finish()
if __name__=='__main__':figure()
