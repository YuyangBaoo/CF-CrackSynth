"""Dimensions are typographic points, y increasing down the page."""
import csv,io,hashlib,json,math,itertools,re,os,sys
from pathlib import Path
import numpy as np
from PIL import Image,ImageOps,ImageColor
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fonts
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader
import pymupdf as fitz
B=Path(__file__).resolve().parent
S=Path(os.environ.get('CP_RECORDS',B.parent)).expanduser().resolve();A=B/'art';A.mkdir(exist_ok=True)
R=B/'rep'/'data'
ORIG=S/'analysis'
INK='#172F3C';MID='#465F6A';LIGHT='#8096A1'
NAVY='#435F80';TEAL='#006E69';CYAN='#007C80';HOT='#B64C21';PLUM='#6E568B'
PALE='#E6F3F0';BLUE='#E8EFF5';RUST='#FBEEE6';LAV='#F1EDF6';GREY='#F3F6F7'
RULE='#C5D3D8';MAJOR='#93ADB5';SOFT='#DBE4E7';DARK='#0C171E';WHITE='#FFFFFF'
CROP='#FFCE51'
RICHTP='#F9FBF8';RICHFN='#4F7F9D';RICHFP='#FFAC52'
def register_typefaces():
    if os.environ.get('CP_LIBERATION_SANS'):
        folder=Path(os.environ['CP_LIBERATION_SANS']).expanduser()
        names=['LiberationSans-'+x+'.ttf' for x in ('Regular','Bold','Italic','BoldItalic')]
    else:
        folder=Path(os.environ.get('CP_ARIAL','C:/Windows/Fonts')).expanduser()
        names=['arial.ttf','arialbd.ttf','ariali.ttf','arialbi.ttf']
    if not all((folder/f).is_file()for f in names):
        raise FileNotFoundError('Set CP_ARIAL or CP_LIBERATION_SANS to a folder containing the four font files listed in the guide.')
    for code,name in zip('ABIJ',names,strict=True):
        fonts.registerFont(TTFont(code,str(folder/name)))
register_typefaces()
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def rows(f):
    with open(f,encoding='utf-8-sig',newline='')as g:return list(csv.DictReader(g))
def find(section,name='macro',**cond):
    [m]=[r for r in rows(ORIG/section/(name+'.csv')) if all(r[k]==v for k,v in cond.items())]
    return m
def training_display(number):
    from rep.view_profiles import load
    return load(B/'cases',number)
def col(c):return HexColor(c)
def pixels(c):return np.array(ImageColor.getrgb(c),dtype='uint8')
def sign(x,d=2):
    s=f'{x:+.{d}f}'
    return s.replace('-','−')
def num(x,d=2):return f'{x:.{d}f}'.replace('-','−')
def width(s,size=8.5,b=False):return fonts.stringWidth(str(s),'B' if b else 'A',size)
def shade(a,f,base=WHITE):
    return '#%02x%02x%02x'%tuple(np.rint(pixels(a)*f+pixels(base)*(1-f)).astype('uint8'))
class Plate:
    def __init__(self,n,h,title,w=504,photo=False):
        self.w=w;self.h=h;self.n=n;self.o=A/f'Fig{n}.pdf'
        self.title=title;self.photo=photo
        self.c=canvas.Canvas(str(self.o),pagesize=(w,h),pageCompression=1,invariant=True,initialFontName="A",initialFontSize=8.5)
        self.c.setTitle(title);self.c.setAuthor('Y. Bao et al.')
        self.c.setCreator('Research figures')
        self.words=[];self.images=[];self.links=[]
        self.c.setLineJoin(1)
    def text(self,x,y,s,size=8.6,color=INK,b=False,align='left',limit=None,italic=False,turn=0):
        s=str(s);c=self.c
        f=('J' if b else 'I') if italic else ('B' if b else 'A')
        L=fonts.stringWidth(s,f,size)
        if limit is not None:assert L<=limit+.15,(s,L,limit)
        assert size>=7.98,(s,size)
        shift={'left':0,'center':L/2,'right':L}[align]
        if not turn:
            assert x-shift>=-0.1 and x-shift+L<=self.w+.1 and y-size/2>=-.5 and y+size*.6<=self.h+.5,(s,x,y,L)
        self.words.append((s,x-shift,y,L,size,turn))
        c.saveState();c.translate(x,self.h-y)
        if turn:c.rotate(turn)
        c.setFillColor(col(color));c.setFont(f,size)
        c.drawString(-shift,-.345*size,s)
        c.restoreState()
        return L
    def center(self,x,y,s,size=8.6,color=INK,b=False,limit=None,**kw):return self.text(x,y,s,size,color,b,'center',limit,**kw)
    def right(self,x,y,s,size=8.6,color=INK,b=False,limit=None,**kw):return self.text(x,y,s,size,color,b,'right',limit,**kw)
    def line(self,x,y,u,v,color=RULE,lw=.6,dash=None):
        c=self.c;c.saveState();c.setStrokeColor(col(color));c.setLineWidth(lw)
        if dash:c.setDash(dash)
        c.line(x,self.h-y,u,self.h-v);c.restoreState()
    def poly(self,points,fill=None,color=None,lw=.6,close=True):
        c=self.c;c.saveState()
        p=c.beginPath();p.moveTo(points[0][0],self.h-points[0][1])
        for x,y in points[1:]:p.lineTo(x,self.h-y)
        if close:p.close()
        if fill:c.setFillColor(col(fill))
        if color:c.setStrokeColor(col(color));c.setLineWidth(lw)
        c.drawPath(p,fill=int(fill is not None),stroke=int(color is not None));c.restoreState()
    def rect(self,x,y,w,h,fill=None,edge=None,lw=.55):
        c=self.c;c.saveState()
        if fill:c.setFillColor(col(fill))
        if edge:c.setStrokeColor(col(edge));c.setLineWidth(lw)
        c.rect(x,self.h-y-h,w,h,fill=int(fill is not None),stroke=int(edge is not None));c.restoreState()
    def circle(self,x,y,r,fill,color=None,lw=.55):
        c=self.c;c.saveState()
        if fill:c.setFillColor(col(fill))
        if color:c.setStrokeColor(col(color));c.setLineWidth(lw)
        c.circle(x,self.h-y,r,fill=int(fill is not None),stroke=int(color is not None));c.restoreState()
    def mark(self,x,y,r,fill,shape='o',edge=None,lw=.55):
        if shape=='s':self.rect(x-r,y-r,2*r,2*r,fill,edge,lw)
        elif shape=='d':self.poly([(x-r*1.25,y),(x,y-r*1.25),(x+r*1.25,y),(x,y+r*1.25)],fill,edge,lw)
        elif shape=='^':self.poly([(x-r*1.2,y+r*.86),(x,y-r*1.3),(x+r*1.2,y+r*.86)],fill,edge,lw)
        elif shape=='x':
            self.line(x-r,y-r,x+r,y+r,fill,lw)
            self.line(x-r,y+r,x+r,y-r,fill,lw)
        else:self.circle(x,y,r,fill,edge,lw)
    def arrow(self,x,y,u,v,color=MID,lw=.9,size=3.6):
        d=math.hypot(v-y,u-x);e=(u-x)/d;f=(v-y)/d
        a=u-e*size;b=v-f*size
        self.line(x,y,a,b,color,lw)
        self.poly([(u,v),(a-.57*f*size,b+.57*e*size),(a+.57*f*size,b-.57*e*size)],color)
    def panel(self,y,letter,title,note='',x=1,w=None,rule=True):
        w=w or self.w-x-1
        self.text(x,y,'('+letter+')',10.65,INK,True)
        L=self.text(x+18,y,title,10.45,INK,True)
        if note:self.right(x+w,y,note,8.4,MID,False,limit=w-28-L)
        if rule:self.line(x,y+9,x+w,y+9,MAJOR,.68)
    def img(self,a,x,y,w,h=None,fit=True,frame=None,dpi_limit=850,sample='rgb'):
        if not isinstance(a,Image.Image):a=Image.fromarray(a)
        aw,ah=a.size
        h=h if h else ah/aw*w
        if fit:
            k=min(w/aw,h/ah)
            x+=(w-aw*k)/2;y+=(h-ah*k)/2
            w=aw*k;h=ah*k
        if min(aw/w,ah/h)*72>dpi_limit+30 and sample=='rgb':
            a=a.resize((round(w*dpi_limit/72),round(h*dpi_limit/72)),Image.Resampling.LANCZOS)
        if a.mode!='RGB':a=a.convert('RGB')
        dpi=min(a.width/w,a.height/h)*72
        assert dpi>299,(dpi,x,y,w,h,aw,ah)
        self.images.append(dict(x=x,y=y,w=w,h=h,source=[aw,ah],embedded=a.size,dpi=round(dpi,1)))
        self.c.drawImage(ImageReader(a),x,self.h-y-h,w,h,mask=None)
        if frame:self.rect(x,y,w,h,None,frame,.48)
        return x,y,w,h
    def finish(self):
        self.c.showPage();self.c.save()
        doc=fitz.open(self.o)
        assert len(doc)==1
        if self.photo:
            # Display the source and licensing alongside the data in PDF metadata.
            rights='IBM Research. Cracks in the Foundation (CiF). CDLA-Permissive-2.0. https://cdla.dev/permissive-2.0/'
            doc.set_metadata(dict(doc.metadata,subject=rights,keywords='CiF, CDLA-Permissive-2.0, https://cdla.dev/permissive-2.0/'))
            from xml.sax.saxutils import escape
            rights=rights+'\n\n'+(B/'LICENSE-CDLA-2.0.txt').read_text(encoding='utf-8-sig')
            doc.set_xml_metadata('''<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:xmpRights="http://ns.adobe.com/xap/1.0/rights/" xmlns:dc="http://purl.org/dc/elements/1.1/" xmpRights:WebStatement="https://cdla.dev/permissive-2.0/"><dc:rights><rdf:Alt><rdf:li xml:lang="x-default">'''+escape(rights)+'''</rdf:li></rdf:Alt></dc:rights></rdf:Description></rdf:RDF></x:xmpmeta><?xpacket end="w"?>''')

            buf=doc.tobytes(garbage=3,deflate=True)
            doc.close();self.o.write_bytes(buf)
            doc=fitz.open(self.o)
        pg=doc[0]
        print(self.o.name,self.w,self.h,len(self.words),'raster',len(self.images),'lowest dpi',min((t['dpi'] for t in self.images),default=None),round(self.o.stat().st_size/1e6,2),'MB')
        for x in pg.get_fonts():
            if not doc.extract_font(x[0])[3]:
                raise ValueError(('unembedded',x))
        for label,d in [('review',148),('inline',390)]:
            pm=pg.get_pixmap(dpi=d,alpha=False)
            pm.save(str(A/(self.o.stem+'_'+label+'.png')))
        doc.close()
        log=dict(title=self.title,words=self.words,images=self.images,dims=[self.w,self.h])
        (A/(self.o.stem+'.json')).write_text(json.dumps(log,ensure_ascii=False,indent=1),encoding='utf8')
