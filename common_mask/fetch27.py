"""Acquire public data archives. Treat contents as data only. Report hashes."""
import hashlib,time,sys
from pathlib import Path
from urllib.request import Request,urlopen
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile
from collections import Counter
SOURCES={
 'xu':('https://data.mendeley.com/public-files/datasets/zs3t38sxds/files/552a01e1-6e44-48eb-ab34-a7f9ce125ba6/file_downloaded',3979890707,'9eb84c27c7a086c8a9779e7290c064ca43df6a17d857626769a1c03af17b499e'),
 'airport':('https://data.mendeley.com/public-api/zip/3v5r2fxf89/download/1',121208578,None),
 'brazil':('https://data.mendeley.com/public-api/zip/t576ydh9v8/download/4',230282117,None),
 'a12':('https://codeload.github.com/ZheningHuang/NHA12D-Crack-Detection-Dataset-and-Comparison-Study/zip/a6b834ec078629fadad506653efb376ec68e9270',None,None)
}
def fetch(name):
 url,size,sha=SOURCES[name]
 f=Path('sources')/(name+('.rar'if name=='xu'else'.zip'))
 f.parent.mkdir(exist_ok=True)
 t=time.time()
 if not f.is_file():
  temp=f.with_suffix('.part')
  for i in range(6):
   begin=temp.stat().st_size if temp.exists()else 0
   if size and begin==size:break
   try:
    headers={'User-Agent':'crack-map-reproduction/1.0'}
    if begin:headers['Range']=f'bytes={begin}-'
    with urlopen(Request(url,headers=headers),timeout=80)as r:
     if begin and r.status==206:assert r.headers['Content-Range'].startswith('bytes '+str(begin)+'-')
     else:assert r.status==200;begin=0
     with temp.open('ab' if begin else 'wb')as w:
      prev=begin//(100*2**20)
      while chunk:=r.read(2**20):
       w.write(chunk)
       if w.tell()//(100*2**20)>prev:
        prev=w.tell()//(100*2**20)
        print(name,w.tell(),round(time.time()-t),flush=True)
    if size:assert temp.stat().st_size==size
    break
   except Exception as e:
    print(name,type(e).__name__,str(e)[:84],flush=True)
    if i==5:raise
    time.sleep(2+i)
  temp.rename(f)
 if size:assert f.stat().st_size==size
 with f.open('rb')as z:dig=hashlib.file_digest(z,'sha256').hexdigest()
 if sha:assert dig==sha
 print('source',name,f.stat().st_size,dig,flush=True)
 return f
def members(name):
 f=fetch(name)
 if name=='xu':
  import libarchive
  keys=[]
  with libarchive.file_reader(str(f)) as items:
   for item in items:
    if item.isfile:keys.append(item.pathname)
 else:
  with ZipFile(f)as z:keys=[i.filename for i in z.infolist() if not i.is_dir()]
 print('catalog',name,len(keys),Counter((Path(k).parent.name,Path(k).suffix)for k in keys).most_common(16))
 (f.parent/(name+'.list')).write_text('\n'.join(keys),encoding='utf8')
if __name__=='__main__':
 with ThreadPoolExecutor(3)as pool:list(pool.map(members,sys.argv[1:]))
