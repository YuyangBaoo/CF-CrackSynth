"""Local development data only. No new external test images or target test outcomes."""
import sys, json, hashlib, time
from pathlib import Path
import numpy as np
import material as m, matrix, startup, anchors
def sha(a):return hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()
def cache(z,out):
 out.mkdir(exist_ok=True)
 for i in [0,3,2,4,1,5]:
  domain=(m.D+['tut_crack'])[i];t=time.monotonic()
  if i==5:
   f,u,v=m.dev_split(z)
   jobs=[('train',f),('val',v),('proxy',u)]
  else:jobs=[(k,matrix.getrows(z,domain,k))for k in ('train','val')]
  for split,rr in jobs:
   p=out/(domain+'_'+split+'.npz')
   if p.exists():continue
   ids=np.array([a['sample_id']for a in rr])
   assert not any(r['split']=='test' for r in rr)
   data=m.arr(z,rr,need_mask=(split!='proxy'))
   pack=dict(x=data) if split=='proxy' else dict(x=data[0],y=data[1])
   pack['id']=ids
   with p.with_suffix('.part').open('xb')as f:np.savez(f,**pack)
   p.with_suffix('.part').rename(p)
   print(p,len(rr),round(time.monotonic()-t,2),{k:sha(x)for k,x in pack.items()})
if __name__=='__main__':
 f,z=m.open_archive(sys.argv[1])
 with f,z:cache(z,Path('dev'))
 for i in m.D:
  print(i,startup.load(Path(sys.argv[2]) /i/'0')[1]['sha256'])
 print('done')
