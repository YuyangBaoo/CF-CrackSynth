"""Assignment of negatives by the training policy. Reference labels never enter the screen."""
from graphic import *
BAD="#DF500D"
FREE="#98CACE"
def counts():
    audit=read(L/"teachers.json")
    assert len(audit)==2400
    a=[];b=[]
    for i,k in enumerate(D):
        r=rows(L/"occupancy"/f"{i}_tutproxy"/"teacher.csv")
        s=[z for z in audit if z['source']==k]
        assert len(r)==64 and len(s)==480 and all(z["source"]==k for z in r)
        a.append([sum(int(z[l]) for z in r) for l in ("native","missed","allowed")])
        b.append([sum(int(z[l]) for z in s) for l in ("Y","YV","V")])
    t,c=np.array(a),np.array(b)
    assert t.sum(0)[:2].tolist()==[636985,205150] and round(100*c.sum(0)[1]/c.sum(0)[0],2)==89.57
    return 100*t[:,1]/t[:,0],100*c[:,1]/c[:,0]
def screen():
    with np.load(B/'cases/audit_crop.npz') as d:
        raw=d["raw"]
        g=(d['ref']&7)>0
        ok=d['v'][0]
    z=np.count_nonzero(ok & g)
    assert z==1062 and g.sum()==2226 and ok.sum()==55031
    row=choose(read(L/'teachers.json'),source=D[0],uid='cif/330')
    assert [row[k] for k in ['YV','Y','V']]==[z,g.sum(),ok.sum()]
    a=gridcolor(ok,FREE,DARK)
    a[g&~ok]=pixels(WHITE)
    a[g&ok]=pixels(BAD)
    p=Plate(1,396,'How much of a labeled crack passes a background screen?',photo=True)
    for i,(lab,ar) in enumerate([('CiF image 330',raw),('Reference',gridcolor(g,WHITE,DARK)),('Screened pixels',a)]):
        x=3+i*171
        p.panel(10,'abc'[i],lab,x,156,12.1)
        if i==0:p.img(ar,x,23,156,frame=RULE)
        else:p.gridmap(ar,x,23,156,edge=RULE)
    for x,c,lab in [(18,DARK,'Excluded'),(112,FREE,'Negative'),(204,WHITE,'Crack excluded'),(324,BAD,'Crack labeled negative')]:
        p.swatch(x,193,c,lab,10.7,MAJOR if c==WHITE else None)
    p.line(3,207,501,207,RULE,.7)
    p.panel(224,'d','Labeled crack pixels assigned to the negative set (%)',3,498,12.25,'left')
    p.key(370,224,'o',TEAL,'TUT',10.8)
    p.key(443,224,'s',MIXED,'CiF',10.8)
    p.text(4,247,'Teacher',10.9,MID,True)
    f=linear(94,482,0,100)
    for x in range(0,101,20):
        p.center(f(x),247,str(x),10.9,MID)
        p.line(f(x),257,f(x),386,SOFT,.66)
    t,c=counts()
    for j,name in enumerate(names):
        y=268+26.8*j
        p.text(4,y,name,11.3,INK,limit=87)
        u,v=t[j],c[j]
        p.line(f(u),y,f(v),y,"#A4B6B9",1.46)
        p.mark(f(u),y,4.2,TEAL,"o",WHITE,.55)
        p.mark(f(v),y,3.75,MIXED,"s",WHITE,.55)
        p.right(f(u)-8,y,f'{u:.1f}',10.7,REAL,True)
        p.text(f(v)+8,y,f'{v:.1f}',10.7,GOLDD,True)
    p.finish()
if __name__=='__main__':screen()
