"""Offline archive reader and reference replay. Never mounts a target-test label
into an adaptation iterator. Supported inputs are the frozen CF-CrackGuard parts."""
from pathlib import Path
import io, csv, zipfile, json, hashlib, numpy as np, torch, time
from PIL import Image
from audit_archive import open_parts
P='cf-cracksynth/'
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
TUT_EXCLUDE={'road_axdbpkC','wall_JZxtMwQ','wall_NPdLFRe','wall_vHDdRxg',
             'wall_RRTmgDx','wall_peuUSLT','wall_uyVpVxR','weld_pQLEScS'}
def sid(x):return hashlib.sha256(x.encode('utf8')).hexdigest()
def model():
    import segmentation_models_pytorch as smp
    return smp.Unet(encoder_name='resnet18',encoder_weights=None,in_channels=3,classes=1)
def open_archive(path):
    if (Path(path)/'CPENG9187.portable.json').is_file():
        from portable import Directory
        from contextlib import nullcontext
        return nullcontext(),Directory(path)
    raw=open_parts(path)
    z=zipfile.ZipFile(raw)
    return raw,z
def read(z,n):return z.read(P+n)
def records(z,name):
    return [json.loads(s) for s in read(z,'database/canonical/manifests/'+name+'.jsonl').decode('utf-8-sig').splitlines() if s.strip()]
def load(z,r,side=256,*,need_mask=False):
    with Image.open(io.BytesIO(read(z,r['image']))) as im:
        rgb=np.array(im.convert('RGB').resize((side,side),Image.Resampling.BILINEAR),np.uint8)
    if not need_mask:return rgb
    with Image.open(io.BytesIO(read(z,r['label']))) as im:
        gt=np.array(im.convert('L').resize((side,side),Image.Resampling.NEAREST))>0
    return rgb,gt
def arr(z,rr,side=256,*,need_mask=False):
    imgs=[load(z,r,side,need_mask=need_mask) for r in rr]
    if need_mask:
        x,y=zip(*imgs)
        return np.stack(x),np.stack(y)
    return np.stack(imgs)
def checkpoint(z,domain='cracktree260',branch='real_only',seed=0):
    if seed not in [0,1,2]:raise ValueError('archive seeds')
    if branch not in ('real_only','csf50k_full40k','real_aug'):raise ValueError('unsupported branch')
    b='supplement_results_v4/seed0_baselines/baselines/' if seed==0 else 'comparisons/outputs/final_baseline_results/baselines/'
    p=f'{b}{domain}/{branch}/seed{seed}/'
    raw=read(z,p+'best.pt')
    state=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
    return state,dict(sha256=hashlib.sha256(raw).hexdigest(),path=p,keys=len(state))
def image_tensor(a,device):
    return torch.as_tensor(a,device=device).permute(0,3,1,2).contiguous().float().div_(255.)
@torch.inference_mode()
def predict(net,x,*,flip=False,batch=16):
    dev=next(net.parameters()).device
    net.eval()
    ans=[]
    for i in range(0,len(x),batch):
        im=image_tensor(x[i:i+batch],dev)
        sc=net(im).sigmoid()
        if flip:
            for dims in [(2,),(3,),(2,3)]:
                sc=torch.maximum(sc,net(im.flip(dims)).sigmoid().flip(dims))
        ans.append(sc[:,0].cpu().numpy())
    return np.concatenate(ans)
def per_image_dice(y,s,t=.5,legacy=False):
    p=s>=t
    den=y.sum((1,2))+p.sum((1,2))
    tp=(p&y).sum((1,2))
    if legacy:return float(np.mean((2*tp+1e-8)/(den+1e-8)))
    return float(np.mean(2*tp[den>0]/den[den>0])) if (den>0).any() else None
def replay(z,domain='cracktree260',branch='real_only',seed=0,device='cuda'):
    weights,info=checkpoint(z,domain,branch,seed)
    net=model()
    net.load_state_dict(weights,strict=True)
    net.to(device).eval()
    rec=records(z,domain)
    val=[r for r in rec if r['split']=='val']
    x,y=arr(z,val,need_mask=True)
    s=predict(net,x)
    got=per_image_dice(y,s,legacy=True)
    h=list(csv.DictReader(io.StringIO(read(z,info['path']+'history.csv').decode('utf-8-sig'))))
    top=max(h,key=lambda r:float(r['val_dice']))
    info.update(epochs=len(h),best_val_epoch=int(top['epoch']),val_count=len(val),
                reference_dice=float(top['val_dice']),loaded_dice=got,diff=got-float(top['val_dice']),
                parameter_count=sum(t.numel() for t in net.parameters()))
    return info
def dev_split(z,salt='9187-development-v1'):
    # The official TUT validation is used only for global model selection.
    # No official test files are opened by this function.
    rows=records(z,'tut_crack')
    train=[r for r in rows if r['split']=='train' and r['sample_id'].split('/')[-1] not in TUT_EXCLUDE]
    valid=[r for r in rows if r['split']=='val']
    train.sort(key=lambda r:sid(salt+'|'+r['sample_id']))
    n=round(.8*len(train))
    return train[:n],train[n:],sorted(valid,key=lambda r:r['sample_id'])
if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('archive')
    ap.add_argument('--device',default='cuda')
    args=ap.parse_args()
    f,z=open_archive(args.archive)
    with f,z:
        for branch in ['real_only','csf50k_full40k']:
            print(json.dumps(replay(z,branch=branch,device=args.device)))
