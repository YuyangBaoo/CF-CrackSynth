from pathlib import Path
import csv,sys,hashlib,json,collections,platform
from datetime import datetime
import numpy as np
import PIL
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,"sha256").hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def save(f,d):
 p=Path(f)
 s=(json.dumps(d,sort_keys=True,indent=1,allow_nan=False)+"\n").encode()
 if p.exists():assert p.read_bytes()==s
 else:p.write_bytes(s)
def main():
 log=[];meta={}
 enrolled=read('cohort.json')
 for d in sorted(Path('inputs').glob('*/receipt.jsonl')):
  group=d.parent.name
  for line in d.read_text('utf-8').splitlines():
   time,status,name,row=json.loads(line)
   assert status=='ok' and set(row)=={'start','end','attempt','sha256','bytes'}
   log.append(dict(row,collection=group,name=name))
 log.sort(key=lambda a:(a["collection"],a["name"]))
 assert len(log)==len(enrolled)==1046
 pub='2026-12-30T09:05:19Z'
 assert min(datetime.fromisoformat(v["start"]) for v in log)>datetime.fromisoformat(pub)
 save('retrieval.json',log)
 for g in ('bridge','uk','lsu','nccd','bridge_support','lsu_support'):
  records=read('decoded/'+g+'/raw.json')
  rows=records['rows']
  meta[g]=dict(n=len(rows),**records["stat"],orientation_changes=sum(r["source"].get("adjusted",False) for r in rows))
  if g=='bridge':meta[g]['vertices_outside']=sum(r["source"]['off_canvas_vertices']for r in rows)
  if g=='lsu':meta[g]['groups']=dict(collections.Counter(r["source"]['camera']for r in rows))
  print(g,meta[g])
 with open('image_class.csv',encoding='utf-8',newline='')as f:records=list(csv.DictReader(f))
 discord={}
 for key in ('Cracked','Uncracked'):
  vals=[int(r['foreground'])for r in records if r['classification']==key]
  nz=[v for v in vals if v>0]
  discord[key]=dict(images=len(vals),nonempty=len(nz),median_foreground_nonempty=int(np.median(nz)),positive_pixels=sum(vals))
 assert sum(v['positive_pixels']for v in discord.values())==meta['nccd']['native_pos']
 assert len(records)==sum(v['images']for v in discord.values())==5388
 print(discord)
 stats=dict(lock=sha('lock.json'),published=pub,tag='registered-pairs-v2.0.0',commit='47f671e126429f3e35e5fc47a21a7cfad2234323',receipt=sha("retrieval.json"),prior_sha256=sha("past.npz"),classification=discord,classification_link=sha("image_class.csv"),counts=meta,decode=dict(numpy=np.__version__,pillow=PIL.__version__,python=platform.python_version()))
 save('access.json',stats)
if __name__=='__main__':main()
