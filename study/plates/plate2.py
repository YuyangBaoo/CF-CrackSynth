"""Before-adaptation source responses and binary union geometry on the original CFD 094 example."""
from graphic import *
from scipy.special import expit
from scipy.ndimage import distance_transform_edt
A1="#F8B632";B1="#35BFD3";JOIN="#E96785"; Y0="#F5F5EA"
def score(z):
    signal=expit(z)
    u=pixels(DARK).astype("f4")
    return np.rint(u+(pixels("#F9FEF3")-u)*signal[...,None]).astype("u1")
def draw():
    with np.load(L/'historical.npz') as x,np.load(L/'carrier_maps.npz')as m:
        assert np.array_equal(x['slots'],m['slots']) and x['slots'][0]==54
        y=archived_mask('cfd/train/000054')
        a,b=x['known'][0,:,0]
        za,zb=m["responses"][0]
    assert (y.sum(),a.sum(),b.sum(),(a&b).sum(),(a&y).sum(),(b&y).sum())==(606,1372,909,29,17,0)
    p=Plate(2,404,"Which labels does an insertion pair determine?")
    def crop(z):return z[96:]
    def face(a=None,b=None):
        out=gridcolor(y,Y0,DARK)
        if a is not None:out[a]=pixels(A1)
        if b is not None:out[b]=pixels(B1)
        if a is not None and b is not None:out[a&b]=pixels(JOIN)
        return crop(out)
    def page(u,v,size,name,title,z):
        p.panel(v-12,name,title,u,size,11.45)
        p.gridmap(z,u,v,size)
    # Each input view starts from the same photograph. Binary paths are displayed only to explain geometry.
    page(3,83,122,'a','CFD 094',face())
    p.center(64,172,"Native crack",10.7,MID)
    p.center(64,186,"label withheld",10.7,MID,italic=True)
    for i,(nm,tag,arr,sz) in enumerate([("A","b",face(a),za),("B","c",face(None,b),zb)]):
        v=23+119*i
        page(154,v,135,tag,"Mask geometry "+nm,arr)
        page(366,v,135,"de"[i],"Score "+nm,score(crop(sz)))
        w=v+42.2
        p.route([(126,121.1),(138,121.1),(138,w),(151,w)],NAVY,1.2,5)
        p.arrow(292,w,363,w,NAVY,1.2,5)
    p.border(303,42,48,166,NAVY,r=5,lw=.9,dash=[4.3,2.5],fill=WHITE)
    for pos in (65.2,184.2):
        for l in range(7):
            depth=3-abs(3-l)
            height=22-4.3*depth
            p.rect(308.8+5.3*l,pos+depth*4.5-height/2,4.3,height,[TEAL,NAVY,"#597391","#8295A4"][depth])
    p.center(327,103,'Shared',10.5,INK,True)
    p.center(327,116,'U-Net',10.5,INK,True)
    p.line(309,127,345,127,RULE,.65)
    p.center(327,139,'Images',10.1,NAVY,True)
    p.center(327,151,'only',10.1,NAVY,True)
    for jj,cc in enumerate(np.linspace(0.,1.,128)):
        background=pixels(DARK).astype('f4')
        facecolor="#%02x%02x%02x"%tuple(np.rint(background+(pixels("#F9FEF3")-background)*cc).astype('u1'))
        p.rect(384+jj*.75,237,.95,5.5,facecolor)
    p.rect(384,237,96,5.5,None,MAJOR,.45)
    p.center(374,239.7,'0',10,MID)
    p.center(490,239.7,'1',10,MID)
    p.line(3,252,501,252,RULE,.62)
    p.panel(266,"f","Allowed pairs of labels",3,498,12.3,"left")
    # Map and exact admissible outcomes for four site classes.
    pix=gridcolor(a|b,WHITE,DARK)
    pix[a]=pixels(A1);pix[b]=pixels(B1);pix[a&b]=pixels(JOIN)
    p.gridmap(crop(pix),3,276,190)
    p.center(269,287,"Location",11.1,MID,True)
    p.center(389,287,"( View A,  View B )",11.1,MID,True)
    p.line(219,295,500,295,RULE,.75)
    for i,(tag,mask,colour,opts)in enumerate([
        ("Outside both",~(a|b),DARK,[(0,0),(1,1)]),
        ("A only",a&~b,A1,[(1,0),(1,1)]),
        ("B only",b&~a,B1,[(0,1),(1,1)]),
        ("Both",a&b,JOIN,[(1,1)])]):
        v=308+i*25.3
        p.swatch(225,v,colour,tag,11.5)
        for j,(aa,bb)in enumerate(opts):
            u=339+(j if len(opts)>1 else 1)*78
            for k,hit in enumerate((aa,bb)):
                p.circle(u+k*24,v,5,TEAL if hit else WHITE,TEAL,1.2)
        if len(opts)==2:p.center(390,v,'or',10.65,MID,italic=True)
        p.right(496,v,format(mask.sum(),','),10.5,MID)
    p.right(496,287,'Full grid',11.1,MID,True)
    for u,x,lab in [(284,True,"Crack"),(389,False,"Background")]:
        p.circle(u,267,4.4,TEAL if x else WHITE,TEAL,1.15)
        p.text(u+10,267,lab,10.8,INK)
    p.finish()
if __name__=="__main__":draw()
