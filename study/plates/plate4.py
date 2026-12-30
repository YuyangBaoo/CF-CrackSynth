"""Paired differences in field ranking, grouped by the training collection.
The upper whiskers span three schedules. Only the lower panel shows resampling intervals.
"""
from graphic import *
keys=[("direct","Paired − Direct","o",REAL),("union_shuffle","Paired − Shuffled","s",MIXED)]
def rule(p,x0,x1,y0,y1,lo,hi,ticks):
    x=linear(x0,x1,lo,hi)
    for t in ticks:
        color=MID if t==0 else SOFT
        p.line(x(t),y0,x(t),y1,color,.78 if t==0 else .55,[3,2] if t==0 else None)
        p.line(x(t),y1,x(t),y1+3,MID,.7)
        p.center(x(t),y1+11,num(t,0 if t==round(t) else 1),10.75,INK)
    p.line(x0,y1,x1,y1,MID,.8)
    return x
def interval(p,x,y,e,lo,hi,k,s=3.6):
    _,_,marker,color=keys[k]
    assert lo<=e<=hi
    for z in [lo,hi]:p.line(x(z),y-2.7,x(z),y+2.7,color,1)
    p.line(x(lo),y,x(hi),y,color,1.25)
    p.mark(x(e),y,s,color,marker,WHITE,.4)
def figure():
    a=read(PUB/'primary/primary.json')
    g=read(PUB/'evidence/groups/checks.json')
    assert a["usable"]==10000
    p=Plate(4,518,"Training source and sampling uncertainty in the two field collections")
    for k,((name,lab,s,c),loc) in enumerate(zip(keys,[146,275])):
        p.key(loc,11,s,c,lab,11.75)
    p.text(3,39,'Training source',11.6,INK,True)
    for d,(title,xx) in enumerate(zip(("Bridge","Masonry"),(99,310))):
        p.panel(39,"ab"[d],title,xx,187,12.6)
        x=rule(p,xx,xx+188,54,232,-1.28,5.28,range(-1,6))
        for j,label in enumerate(names):
            y=70+35.5*j
            if not d:p.text(3,y,label,11.45)
            for k,(key,*_) in enumerate(keys):
                pair=a['contrast'][key]
                z=100*np.array(pair["all"])[d,j]
                assert abs(z.mean()-100*pair["within_domain_source"][d][j])<1e-10
                interval(p,x,y+10*k-5,z.mean(),z.min(),z.max(),k)
    p.center(297,263,'R1 difference (percentage points)',11.6)
    p.panel(296,'c','Mean across both collections',2,498,12.5)
    x=rule(p,149,494,314,477,-.5,3.5,[-.5,0,.5,1,1.5,2,2.5,3,3.5])
    m=[
         ('Photographs','photo','overall'),
         ('Filename blocks','batch','overall'),
         ('Appearance groups','appearance','overall'),
         ('Photos and seeds','photo','seeds_within_source'),
         ('Photos, seeds and sources','photo','sources_and_seeds'),
    ]
    for i,(name,t,a0) in enumerate(m):
        y=330+32.5*i
        p.text(3,y,name,11.45,INK,False,limit=141)
        for k,(key,*_) in enumerate(keys):
            row=g[t+'_'+key][a0]
            total=a["contrast"][key]
            assert row['valid']==10000 and abs(row['pp']-100*total['point'])<1e-7
            if not i:np.testing.assert_allclose(np.array(total['limits'])*100,row['bounds'],atol=1e-8)
            interval(p,x,y+11*k-5.5,row['pp'],*row['bounds'],k,3.8)
    p.center(321.5,507,'R1 difference (percentage points)',11.6)
    p.finish()
if __name__=='__main__':figure()
