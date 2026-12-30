"""Photographs and discrete arrays are from the frozen study cache."""
from plates import *
from case_plate import colors
def mask(a,c1,c0):
    pic=np.empty(a.shape+(3,),np.uint8);pic[:]=pixels(c0);pic[a]=pixels(c1)
    return pic
def map256(p,a,x,y,z,border=RULE):
    # Integer-grid diagrams preserve every entry, with no interpolation.
    k=math.ceil(z/60)
    rgb=a if k==1 else np.repeat(np.repeat(a,k,1),k,0)
    p.img(rgb,x,y,z,sample='map',frame=border)
def blank(p,x,y,w,h,lg,bg=WHITE,col=MID):
    p.rect(x,y,w,h,bg,col,.61);p.center(x+w/2,y+h/2,lg,8.65,col,True,w-4)
def key(p,x,y,c,txt):
    p.rect(x,y-3.3,7,7,c,MID,.33);p.text(x+11,y,txt,8.1,MID)
def method(n=1):
    entry,v0,b,summary=training_display(50)
    i=49
    name=entry['background_id'];assert name=='cif/2928'
    with np.load(R/'screen_train.npz') as q:
        j=list(q['ids']).index(name)
        teacher=q['teacher'][j]
        v=np.unpackbits(q['eligible'][j],axis=1).astype(bool)
    rank=read(S/'models/A/cracktree260_to_cif/rank.json')
    rec=next(row for row in rank['ranks']if row['uid']==name)
    a=[q for q in rank['draws']if q['status']=='accepted'][i]
    assert np.array_equal(v0,v)and a['bg']==name and a['source']==entry['source_id']
    assert rec['rank']==131 and a['seed']==2123 and summary['fingerprint']==a['fingerprint']
    assert summary['totals']==dict(eligible=61068,core=185,support=1348,changed=1326,exterior=59720)
    p=Plate(n,645,'How a screened window becomes a training pair and how the teacher can fail',photo=True)
    p.panel(8,'a','Choose a background and a valid region','CrackTree260 to CiF     ·     real-only start')
    # Show the true input grid at 318 dpi.
    p.img(b,3,27,57,frame=RULE)
    p.center(31.5,94,'CiF 2928',8.45,INK,True)
    p.arrow(65,55,80,55,MID,1)
    p.rect(84,27,102,57,BLUE,NAVY)
    p.center(135,37,'Ranker',9.1,NAVY,True)
    p.center(135,51,'Texture, area and',8.35,INK)
    p.center(135,62,'uncertainty',8.35,INK)
    p.center(135,75,'Rank 131 of 380',8.45,NAVY,True)
    p.center(135,94,'Source seed 1',8.35,MID)
    p.arrow(190,55,204,55,MID,1)
    # These are the original teacher maxima before the 512-grid screen.
    # Only the display uses logarithmic color. Eligibility is read from the frozen mask.
    levels=('#162B43','#2D5770','#318589','#65B29E','#B9DBAB','#F8D984','#FFF1D4')
    def ramp(x):
        colors=np.array([pixels(c)for c in levels])
        return np.rint(np.stack([np.interp(x,np.arange(7),column)for column in colors.T],axis=-1)).astype('uint8')
    heat=ramp(6+np.log10(np.clip(teacher.astype(float),1.e-6,1.)))
    p.img(heat,209,27,57,frame=RULE,sample='map')
    p.center(237.5,94,'Teacher score',8.55,INK,True)
    p.arrow(271,55,285,55,MID,1)
    p.rect(289,27,126,57,PALE,TEAL)
    p.center(352,37,'Screen at 512 × 512',9.1,TEAL,True)
    p.center(352,51,'Keep scores ≤ 0.05',8.35,INK)
    p.center(352,62,'Block ≤ 5 px from scores ≥ 0.10',8.35,INK)
    p.center(352,75,'Require all four subpixels',8.35,INK)
    p.center(352,94,'Seed 0, maximum over four views',8.2,MID)
    p.arrow(419,55,433,55,MID,1)
    p.img(mask(v,'#B9E4D8',DARK),438,27,57,frame=RULE,sample='map')
    p.center(466.5,94,'Eligible mask',8.5,TEAL,True)
    p.text(3,111,'Keep up to 96 valid windows in rank order. The clear radius here is 43 pixels (minimum 32).',8.15,MID,limit=339)
    p.right(378,105.5,'Log scale',8.1,MID,True,40)
    xs,xe=391,493
    strip=np.broadcast_to(ramp(np.linspace(0.,6.,(xe-xs)*10)),(50,(xe-xs)*10,3)).copy()
    p.img(strip,xs,103,xe-xs,5,sample='map')
    p.rect(xs,103,xe-xs,5,None,MAJOR,.3)
    for x0,tick in [(xs,'≤0.000001'),((xs+xe)/2,'0.001'),(xe,'1')]:
        p.line(x0,108,x0,110,MID,.52)
        p.center(x0,116,tick,8.0,MID)
    p.panel(132,'b','Follow the edit across one training row','CiF 2928     ·     pair 50 of 64     ·     draw seed 2123')
    t=summary['profile']
    yy,x0,x1,xx=[t[q]for q in ['row','first','last','center']]
    assert (yy,x0,x1,xx)==(177,164,212,188)
    p.center(39,155,'Native view',8.55,INK,True)
    p.center(143,155,'Row 178',8.55,INK,True)
    map256(p,b,3,165,72)
    p.rect(3+x0*72/256,165+(yy-19)*72/256,49*72/256,39*72/256,None,DARK,1.8)
    p.rect(3+x0*72/256,165+(yy-19)*72/256,49*72/256,39*72/256,None,CROP,.94)
    zoom=b[yy-19:yy+20,x0:x1+1]
    span=72/39
    left=143-49*span/2
    p.arrow(79,201,91,201,MID,.8,3.3)
    view=np.repeat(np.repeat(zoom,9,0),9,1)
    p.img(view,left,165,span*49,frame=MAJOR,sample='map')
    for direction,origin in [(1,left),(-1,left+span*49)]:
        p.line(origin,201,origin+direction*span*24.5,201,INK,1.45)
        p.line(origin,201,origin+direction*span*24.5,201,CROP,.78)
    p.circle(143,201,2.,HOT,WHITE,.7)
    p.center(39,246,'256 × 256',8.05,MID)
    p.center(143,246,'Columns 165–213',8.05,MID)
    p.line(2,256,191,256,MAJOR,.54)
    p.text(3,267,'Full window',8.6,INK,True)
    p.right(191,267,'Pixels',8.5,INK,True)
    for i,(label,field) in enumerate([('Eligible for target losses','eligible'),('Inserted core','core'),('Core and halo','support'),('Any channel changed','changed'),('Eligible exterior','exterior')]):
        p.text(3,279+i*11.3,label,8.25,MID)
        p.right(191,279+i*11.3,f"{summary['totals'][field]:,}",8.4,INK,True)
    p.line(198,151,198,326,MAJOR,.56)
    # The profile reports channel sums and loss assignments, with no donor contour.
    native=np.array(t['native_sum'])/3
    altered=np.array(t['edited_sum'])/3
    region=np.array(t['region'])
    weights=np.array(t['native_weight'])
    assert (int(round(native[24])),int(round(altered[24])))==(179,65)
    p.text(205,155,'Mean RGB',8.5,INK,True)
    p.line(267,155,283,155,NAVY,1.05,[2.45,1.55]);p.text(287,155,'Native',8.25,NAVY)
    p.line(327,155,343,155,HOT,1.25);p.text(347,155,'Edited',8.25,HOT)
    key(p,392,155,'#E1EBF0','Halo')
    key(p,444,155,'#FCE1C9','Core')
    lo,hi=268,501
    step=(hi-lo)/49
    xp=lambda i:lo+step*(i+.5)
    yp=lambda v:214-46*v/255
    for i,label in enumerate(region):
        if label:
            p.rect(lo+i*step,168,step+.009,46,'#FCE1C9'if label==2 else '#E1EBF0')
    for q in (0,128,255):
        p.right(lo-5,yp(q),str(q),8.15,MID)
        p.line(lo,yp(q),hi,yp(q),RULE,.45)
    for vals,c,dash in [(altered,HOT,None),(native,NAVY,[2.2,1.75])]:
        pts=[(xp(i),yp(x))for i,x in enumerate(vals)]
        if dash:
            p.c.saveState();p.c.setDash(dash)
        p.poly(pts,None,c,1.08 if dash else 1.25,False)
        if dash:p.c.restoreState()
    for arr,colr in [(native,NAVY),(altered,HOT)]:
        p.circle(xp(24),yp(arr[24]),2.4,colr,WHITE,.7)
    p.text(205,176,'Col. 189',8.1,MID)
    p.text(205,189,'179',9.0,NAVY,True)
    p.text(205,201,'65',9.0,HOT,True)
    for i in (0,12,24,36,48):
        xpt=xp(i)
        p.line(xpt,214,xpt,217,MID,.6)
        p.center(max(273,min(495,xpt)),223,str(x0+i+1),8.,MID)
    p.text(205,223,'Column',8.15,MID)
    grey=lambda val:'#%02x%02x%02x'%((int(round(val)),)*3)
    link=['#728FB0',GREY,'#007264']
    bands=[('Native',[grey(q)for q in native]),('Edited',[grey(q)for q in altered]),
           ('Edge weight',['#B5C7D4'if wt==1 else '#223F5D' for wt in weights]),
           ('Insert label',[GREY if v!=2 else HOT for v in region]),('Paired loss',[link[v] for v in region])]
    for row,(lbl,values) in enumerate(bands):
        y=236+12*row
        p.text(205,y,lbl,8.28,INK,True)
        for col_no,swatch in enumerate(values):p.rect(lo+col_no*step,y-4.64,step+.012,9.28,swatch)
        p.rect(lo,y-4.64,hi-lo,9.28,None,MAJOR,.42)
    for xx in (22,27):
        p.line(lo+xx*step,230,lo+xx*step,290,HOT,.64)
    for x,clr,tick in [(205,'#B5C7D4','Weight 1'),(278,'#223F5D','Weight 2'),(349,GREY,'Label 0'),(427,HOT,'Label 1')]:
        key(p,x,300,clr,tick)
    for x,clr,tick in [(205,link[0],'Keep stable'),(300,link[1],'No link'),(396,link[2],'Raise response')]:
        key(p,x,314,clr,tick)
    p.line(1,332,503,332,MAJOR,.5)
    nw,ni=len(p.words),len(p.images)
    p.c.saveState();p.c.translate(0,-83)
    p.panel(260,'c','Separate supervision from correspondence','All arms retain the same labeled source replay')
    # Nested comparisons.
    widths=[113,117,117,121];sx=[2,128,258,388]
    specs=[('Hard','Equal weights','on the original view',NAVY,BLUE),('Edge','Twice the weight','on strong edges',NAVY,BLUE),
           ('Insert','Add labeled loss','on the edited view',PLUM,LAV),('Paired','Add exterior and','core comparisons',TEAL,PALE)]
    for j,(name,one,two,cc,gg) in enumerate(specs):
        x=sx[j];ww=113
        p.rect(x,279,ww,48,gg,cc,.62)
        p.center(x+ww/2,289,name,9.4,cc,True)
        p.center(x+ww/2,303,one,8.55,INK)
        p.center(x+ww/2,315,two,8.55,INK)
        if j:p.arrow(sx[j-1]+115,303,x-2,303,MID,.8,3)
    p.line(314.5,327,314.5,336,TEAL,.8)
    p.line(444.5,327,444.5,336,TEAL,.8)
    p.line(314.5,336,444.5,336,TEAL,.8)
    p.center(379.5,346,'Same inputs, labels, start and update count',8.45,TEAL,True)
    p.text(3,343,'Only the last step links corresponding pixel scores.',8.65,INK,True)
    p.panel(367,'d','Check the teacher against independent labels','CiF 330    ·    fixed audit crop    ·    no fitting')
    with np.load(B/'cases/audit_crop.npz')as d:
        im=d['raw'];g=(d['ref']&7)>0;eligible=d['v'][0]
    a=np.count_nonzero(eligible&g);assert a==1062 and g.sum()==2226
    overlay=mask(eligible,'#BBCED9',DARK)
    overlay[g&~eligible]=pixels(WHITE);overlay[g&eligible]=pixels('#D84B0D')
    for j,(name,im)in enumerate([('Photograph',im),('Crack label',mask(g,WHITE,DARK)),('Teacher screen',mask(eligible,'#B9E4D8',DARK)),('Overlap',overlay)]):
        x=2+j*87.5
        p.center(x+41,391,name,8.6,INK,True)
        if j:map256(p,im,x,400,82)
        else:p.img(im,x,400,82,frame=RULE)
    p.line(353,389,353,485,MAJOR,.6)
    p.text(363,399,'Two denominators',9,INK,True)
    p.text(363,416,'Eligible among labeled pixels',8.45,MID)
    p.text(363,429,'1,062 / 2,226',8.6,INK)
    p.right(501,429,f'{a/g.sum():.2%}',9.15,HOT,True)
    p.rect(363,439,138,4.5,GREY);p.rect(363,439,138*a/g.sum(),4.5,HOT)
    p.text(363,457,'Labeled among eligible pixels',8.45,MID)
    p.text(363,470,'1,062 / 55,031',8.6,INK)
    p.right(501,470,f'{a/eligible.sum():.2%}',9.15,TEAL,True)
    p.rect(363,480,138,4.5,GREY);p.rect(363,480,138*a/eligible.sum(),4.5,TEAL)
    key(p,2,497,'#B9E4D8','Teacher-eligible')
    key(p,106,497,WHITE,'Crack label')
    key(p,185,497,'#D84B0D','Labeled crack eligible for negative loss')
    p.line(1,509,503,509,MAJOR,.68)
    p.text(2,522,'Across the 480 audit crops',9.2,INK,True)
    p.text(2,537,'Five teachers pooled',8.45,MID)
    teachers=read(S/'panelresults/teachers.json')
    c=sum(r['YV']for r in teachers)
    for k,x,label,co in [('Y',161,'of crack pixels were eligible',HOT),('V',348,'of eligible pixels were cracks',TEAL)]:
        v=c/sum(r[k]for r in teachers)
        p.text(x,523,f'{v*100:.2f}%',12,co,True)
        p.text(x,538,label,8.55,INK)
    p.line(1,551,503,551,INK,.9)
    p.c.restoreState()
    p.words[nw:]=[(s,x,y+83,w,a,b) for s,x,y,w,a,b in p.words[nw:]]
    for item in p.images[ni:]:item['y']+=83
    p.finish()
if __name__=='__main__':method()
