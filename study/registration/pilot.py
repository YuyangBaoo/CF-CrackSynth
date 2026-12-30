"""Development-only controls. Inputs are the authors' grouped train and validation splits."""
from pathlib import Path
import sys,time,hashlib,os,json,math,contextlib
import numpy as np
import torch
import torch.nn.functional as F
import material as m, anchors, startup, matrix, scenes, intervention as it
D=m.D
B=Path(os.getenv('PAIR_STUDY_ROOT','..'))
def cache(domain,split,gt):
 assert split in ('train','val','proxy') and (split!='val' or gt)
 with np.load(Path("dev")/(domain+'_'+split+'.npz'),allow_pickle=False) as ar:
  ids=ar["id"].tolist()
  return ids,(ar["x"],ar["y"]) if gt else ar["x"]
def old(s,t,arm,seed):
 fn=B/'models/A'/f'{s}_to_{t}'/arm/f'{seed}.json'
 md=json.loads(fn.read_text());k=md['model']
 weight=B/'models/weights'/(k+'.pt')
 if not weight.exists():return None
 ck=torch.load(weight,map_location='cpu',weights_only=True)
 assert anchors.state_hash(ck)==k
 return ck
def train(start,xy,items,seed,fun,updates=100,lr=5e-5,bs=8):
 anchors.setup(seed)
 net=m.model()
 net.load_state_dict(start)
 net.cuda().train()
 for l in net.modules():
  if isinstance(l,torch.nn.modules.batchnorm._BatchNorm):l.eval()
 opt=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01)
 x,y=anchors.data_tensors(*xy,'cuda')
 sx=it.epochs(len(x),bs*updates,50007+seed).reshape(updates,bs)
 tx=it.epochs(len(items),bs*updates,70211+seed).reshape(updates,bs)
 xx,mask=it.collate(items,'cuda')
 hist=[]
 torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
 t0=time.monotonic()
 for j,ii in enumerate(sx):
  ind=torch.as_tensor(ii,device='cuda')
  opt.zero_grad(set_to_none=True)
  a=anchors.seg(net(x.index_select(0,ind)),y.index_select(0,ind))
  k=torch.as_tensor(tx[j],device='cuda')
  im=xx.index_select(0,k)
  roi={key:val.index_select(0,k) for key,val in mask.items()}
  b=fun(net,im,roi)
  loss=a+b
  loss.backward();opt.step()
  hist.append(torch.stack([a.detach(),b.detach()]))
 h=torch.stack(hist).cpu().numpy()
 assert np.isfinite(h).all()
 secs=time.monotonic()-t0
 ck=anchors.cp(net)
 return ck,dict(src=float(h[:,0].mean()),tgt=float(h[:,1].mean()),sec=secs,steps=updates,memGiB=torch.cuda.max_memory_allocated()/2**30,hash=anchors.state_hash(ck))
@torch.no_grad()
def predict(state,x,probs=True):
 net=m.model()
 net.load_state_dict(state)
 net.cuda().eval()
 output=[]
 for j in range(0,len(x),12):
  z=net(m.image_tensor(x[j:j+12],'cuda'))
  output.append((z.sigmoid() if probs else z)[:,0].cpu().numpy())
 return np.concatenate(output)
def metrics(data,pred):
 x,y=data
 s=it.at_fpr_fast(y,pred)
 p=np.rint(np.clip(pred,0,1)*65535).astype(np.int32).ravel()
 a=np.bincount(p,weights=y.ravel().astype(float),minlength=65536)[::-1];b=np.bincount(p,minlength=65536)[::-1]
 ap=(a*np.cumsum(a)/np.maximum(np.cumsum(b),1)).sum()/a.sum()
 return dict(r1=float(s['recall_at_fpr_1pct']),ap=float(ap),dice=m.per_image_dice(y,pred),auc0=float(pred[y].mean()),auc1=float(pred[~y].mean()),cut=s['cut'])
def viewpair(net,im):
 return tuple(net(im[:,i].permute(0,3,1,2).contiguous().float()/255.) for i in (0,1))
def prod(x,y,msk):
 return ((x*msk).sum((-2,-1))*(y*msk).sum((-2,-1))/msk.sum((-2,-1)).clamp_min(1)).sum()
def diff_pair(net,im,roi,variant):
 z,zp=viewpair(net,im)
 c=roi['core'].float();v=roi['placement'];a=roi['support'];o=(v&~a).float()
 t=2 if 'warm' in variant else 1
 p,q=(zp/t).sigmoid(),(z/t).sigmoid()
 ch=(c*(p-q)).sum()
 if 'null' in variant:
  d=((p*p+q*q)*(o+c)).sum()-2*(prod(p,q,c)+prod(p,q,o))
 else:
  d=((p-q).square()*(o+c)).sum()
 score=1-(2*ch+1e-6)/(d+c.sum()+1e-6)
 if variant.startswith('dual'):
  return .2*anchors.seg(zp,c,v)+.2*score
 if variant.startswith('byreg'):
  return .2*score+.1*(F.softplus(-zp)*c).sum()/c.sum()
 if variant.startswith('plain'):
  return .2*(1-(2*(p*c).sum())/(c.sum()+(p.square()*(o+c)).sum()+1e-6))
 return .2*score
def one(s,t,seed,arms,out,do=diff_pair,extra=None):
 source,xy=cache(s,'train',True);ids,xx=cache(t,'train',False);_,va=cache(t,'val',True)
 pre={i:startup.load(B/'A'/s/str(i))[0]for i in sorted({0,1,seed})}
 bank,log=scenes.bank(xx,ids,xy[1],source,pre,K=64,random_order=False)
 if t in D:
  assert json.loads((B/'models/A'/f'{s}_to_{t}'/'rank.json').read_text())['digest']==log['digest']
 print('dev',s,t,len(bank),log['digest'][:12],flush=True)
 if extra is not None:bank=extra(bank)
 for arm in arms:
  t0=time.time();path=out/f'{s}_{t}_{arm}_{seed}.json'
  if path.exists():continue
  if arm=='src':ck=pre[seed];trainlog={}
  elif arm in ['H','v6','v6_unlinked','st','replay','H_edge']:
   ck=old(s,t,arm,seed);trainlog={}
   if ck is None:ck,trainlog=it.adapt(pre[seed],xy,bank,seed,arm)
  else:
   ck,trainlog=train(pre[seed],xy,bank,seed,lambda n,i,r:do(n,i,r,arm))
  scores=metrics(va,predict(ck,va[0]))
  record=dict(source=s,target=t,seed=seed,arm=arm,hash=anchors.state_hash(ck),bank=log['digest'],set='dev_val',train=trainlog,**scores)
  with path.open('x')as f:json.dump(record,f,allow_nan=False)
  print(s,t,arm,*[round(scores[k]*100,3)for k in ['r1','ap','dice']],round(time.time()-t0,1),flush=True)
  del ck
def run(out,directions,arms,do=diff_pair,extra=None):
 out=Path(out);out.mkdir(exist_ok=True);print('R1 AP16 Dice@.5 seconds',flush=True)
 for pair in directions.split(','):
  s,t=[D[int(i)]for i in pair]
  assert s!=t
  one(s,t,0,arms.split(','),out,do,extra)
if __name__=='__main__':run(*sys.argv[1:4])
