"""Partial-label verification. All judgments made before full scoring are read from the sealed files."""
from graphic import *
from survey_pair import expand

UNREAD="#B6C9D1"
CRACK="#FFF6D6"

def picture(p):
    m=read(L/"queries.json")
    r=load_tunnel(m)
    mask,q=r['positive'],r['queried']
    assert m['id']=='1619-8' and m['match']=='3_2'
    assert int((q&mask).sum())==227 and int(q.sum())==1051 and int(mask.sum())==809
    assert np.array_equal(r["sample"]|r["paired"]|r["direct"],q)
    for i,(x,t) in enumerate(zip([4,82,160],["1619-8","Queried","Full"])):
        p.center(x+30,9,"("+chr(97+i)+") "+t,11.55,INK,True)
    p.img(r['rgb'],4,23,60)
    queried=gridcolor(q,DARK,UNREAD)
    queried[q&mask]=pixels(CRACK)
    p.gridmap(queried,82,23,60)
    p.gridmap(gridcolor(mask,CRACK,DARK),160,23,60)
    for i,(x,label) in enumerate([(34,'CTCD'),(112,'1,051 pixels'),(190,'65,536 pixels')]):
        p.center(x,95,label,10.9,MID)
    for x,colr,lab in [(17,CRACK,'Crack'),(83,DARK,'Sound'),(149,UNREAD,'Unread')]:
        p.rect(x,111,8,8,colr,MID if colr==CRACK else None)
        p.text(x+12,115,lab,10.9,INK)

def curve(p,z):
    folder=L/'curves'
    limits=recorded('tunnel','3_2')['comparisons']['direct']['bounds']['shared']
    u,d=expand(folder/'3_2_union.npz'),expand(folder/'3_2_direct.npz')
    m=int(z['valid'])
    assert m==292*65536
    t=m-int(z['positives'])
    f=lambda b:100*float(u.exact(int(b))-d.exact(int(b)))/(m-b)
    start,end=[limits['negative_'+k] for k in ('min','max')]
    vals=np.unique(np.r_[np.linspace(start,end,501).astype('int64'),t])
    for obj in [u,d]:
        a=obj.n[(obj.n>=(start//100))&(obj.n<=end//100)]*100
        vals=np.unique(np.r_[vals,a,a-1])
    vals=vals[(vals>=start)&(vals<=end)]
    yy=np.array([f(b)for b in vals])
    assert np.allclose([yy.min(),f(t),yy.max()],[float(z[k])for k in ('lo','delta','hi')],rtol=1.e-9,atol=1.e-10)
    p.panel(9,'d','CTCD, CFD seed 2',246,254,12)
    x=linear(289,491,98.4,99.52)
    y=linear(98,24,0,6)
    p.center(255,61,'R1 gain (pp)',11,INK,turn=90)
    for v in [0,2,4,6]:
        p.right(282,y(v),str(v),10.7,MID)
        p.line(289,y(v),491,y(v),SOFT if v else MID,.58 if v else .83)
    for v in [98.5,99,99.5]:
        p.line(x(v),98,x(v),101.5,MID,.82)
        p.center(x(v),109,num(v,1),10.7,MID)
    p.center(388,125,'Sound pixels (%)',11.5)
    p.poly(list(zip(x(100*vals/m),y(yy))),None,TEAL,1.55,False)
    for b in [start,end]:
        p.mark(x(100*b/m),y(f(b)),2,TEAL)
    p.text(x(100*start/m)+2,y(f(start))+11,num(f(start),2),10.55,TEAL,True)
    p.right(x(100*end/m)-7,y(f(end))-1,num(f(end),2),10.55,TEAL,True)
    p.mark(x(100*t/m),y(f(t)),3.35,TEAL,"d",WHITE,.52)
    p.center(x(100*t/m),y(f(t))-11,num(f(t),2),10.55,INK,True)

def compare(p,all_rows):
    p.line(3,141,501,141,MAJOR,.66)
    p.line(18,159,42,159,MID,1.23)
    for z in [18,42]:p.line(z,155.9,z,162.1,MID,1.15)
    p.text(49,159,'Partial-label bounds',11.55)
    p.mark(167,159,3.1,TEAL,"d")
    p.text(176,159,'Full-label gain',11.55)
    p.mark(270,159,3.25,HOT,"s")
    p.text(279,159,'Full-label loss',11.55)
    p.text(364,159,'Seeds 0–2, top to bottom',11.45,MID)
    p.text(3,185,'Training source',11.6,INK,True)
    for j,name in enumerate(names):
        yc=220+j*47
        p.text(3,yc,name,11.45,INK)
        if j<4:p.line(3,yc+23.5,501,yc+23.5,SOFT,.53)
    for j,(panel,title,x0,x1,ticks) in enumerate([
        ("tunnel","CTCD",96,280,[-5,0,5,10,15,20]),
        ("sz","SZCrack",312,493,[-4,-2,0,2,4])]):
        p.panel(185,chr(101+j),title,x0,x1-x0,12.5)
        x=linear(x0,x1,ticks[0],ticks[-1])
        for v in ticks:
            p.line(x(v),198,x(v),431,MID if v==0 else SOFT,.78 if v==0 else .55,[3,2]if v==0 else None)
            p.line(x(v),431,x(v),434,MID,.76)
            p.center(x(v),443,num(v,0),10.9)
        p.line(x0,431,x1,431,MID,.8)
        for k,source in enumerate(D):
            for s in range(3):
                z=choose(all_rows,panel=panel,source=source,seed=str(s))
                key=str(k)+'_'+str(s)
                assert z["match"]==key
                g=recorded(panel,key)['comparisons']['direct']['bounds']['shared']
                a,b=100*g['lo'],100*g['hi']
                h=float(z['delta'])
                assert ticks[0]<=a<=h<=b<=ticks[-1] and a*b>0 and z["correct"]=="1"
                yc=220+k*47+12*(s-1)
                p.line(x(a),yc,x(b),yc,MID,1.17)
                for v in [a,b]:p.line(x(v),yc-3.6,x(v),yc+3.6,MID,1.05)
                p.mark(x(h),yc,2.52 if h>0 else 2.36,TEAL if h>0 else HOT,"d"if h>0 else"s",WHITE,.34)
    p.center(296,463,'Paired − Direct in R1 (percentage points)',11.8)

def figure():
    photo=("Luo et al. (2025). Complex Tunnel Crack Dataset. https://doi.org/10.1155/stc/6269747. "
        "https://huggingface.co/datasets/shiweiluo99/tunnel-crack-segmentation-dataset. "
        "CC BY 4.0 https://creativecommons.org/licenses/by/4.0/. Frame 1619-8 at native sampling. "
        "Reference and query maps recolored. Computed intervals and differences by the authors.")
    p=Plate(6,476,"Verifying recall differences on two fixed surveys",photo=photo)
    examples=[r for r in rows(PUB/'audit_results/checked/full.csv') if r['test']=='direct']
    assert len(examples)==30
    picture(p)
    curve(p,choose(examples,panel="tunnel",match="3_2"))
    compare(p,examples)
    p.finish()

if __name__=="__main__":figure()
