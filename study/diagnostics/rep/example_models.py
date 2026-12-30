"""Recover three fitted segmentation models and, optionally, reproduce a case.

The example models archive uses plain numerical arrays. The check and prediction
paths reject object arrays. Prediction is for research inspection only.
"""
from pathlib import Path
import numpy as np,sys,json,csv,os,hashlib,argparse,io
HERE=Path(__file__).resolve().parent
ARMS={'Hard':'H','Insert':'v6_unlinked','Paired':'v6'}
def read(f):return json.loads(Path(f).read_text(encoding='utf-8-sig'))
def sha(b):return hashlib.sha256(b).hexdigest()
def state_key(state):
    h=hashlib.sha256()
    for k,a in sorted(state.items()):
        assert a.dtype in (np.dtype('float32'),np.dtype('int64'))
        assert np.isfinite(a).all()
        h.update(k.encode()+b'\0torch.'+a.dtype.name.encode()+b'\0'+str(tuple(a.shape)).encode()+b'\0')
        h.update(a.tobytes())
    return h.hexdigest()
def checked_models(folder,records=None):
    r=read(folder/'models.json')
    actual={}
    for nm,arm in ARMS.items():
        info=r[nm];f=folder/(nm+'.npz')
        assert info['arm']==arm and info['source']=='cracktree260'and info['seed']==0 and info['threshold']==.1
        assert info['sha256']==sha(f.read_bytes())
        with np.load(f,allow_pickle=False)as handle:x=dict(handle)
        key=state_key(x)
        assert len(x)==info['tensors']and key==info['state']
        if records and not (records/'analysis/C/model.csv').is_file():
            item=read(records/'panelresults'/('cracktree260_0_'+arm+'.json'))
            assert item['model']==key and item['threshold']==info['threshold']
        elif records:
            with (records/'analysis/C/model.csv').open(encoding='utf-8-sig',newline='')as stream:
                [old]=[row for row in csv.DictReader(stream)if row['source']=='cracktree260' and int(row['seed'])==0 and row['arm']==arm]
            assert key==old['model']and float(old['threshold'])==info['threshold']
        actual[nm]=x
        print(nm,len(x),'tensors',key,flush=True)
    return actual
def export(root,folder):
    # Use only with a local study project containing the fitted models.
    sys.path[:0]=[str(root/'core'),str(root/'studyA/core'),str(root)]
    import trainlab as tl,anchors
    folder.mkdir(parents=True,exist_ok=True)
    info={}
    for nm,arm in ARMS.items():
        outcome=read(root/'panelresults'/('cracktree260_0_'+arm+'.json'))
        fit=read(root/'models/A/cracktree260_to_cif'/arm/'0.json')
        key=fit['model']
        assert key==outcome['model']and outcome['threshold']==.1
        state=tl.get_state(root/'models',key)
        nums={k:v.detach().cpu().contiguous().numpy()for k,v in state.items()}
        assert state_key(nums)==anchors.state_hash(state)==key
        output=folder/(nm+'.npz')
        if not output.exists():np.savez(output,**nums)
        info[nm]=dict(arm=arm,source='cracktree260',seed=0,target='cif',state=key,
            threshold=outcome['threshold'],sha256=sha(output.read_bytes()),tensors=len(nums))
    tl.dump(folder/'models.json',info)
    checked_models(folder)
def predict(tiles,state,device):
    import torch,segmentation_models_pytorch as smp
    torch.manual_seed(0)
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cuda.matmul.allow_tf32=False
    net=smp.Unet(encoder_name='resnet18',encoder_weights=None,in_channels=3,classes=1)
    net.load_state_dict({k:torch.from_numpy(v)for k,v in state.items()},strict=True)
    net.to(device).eval()
    parts=[]
    with torch.inference_mode():
        for i in range(0,len(tiles),8):
            batch=torch.as_tensor(tiles[i:i+8],device=device).permute(0,3,1,2).contiguous().float().div_(255.)
            parts.append(net(batch).sigmoid()[:,0].cpu().numpy())
    return np.concatenate(parts)
def photograph(records,provider,j):
    from PIL import Image,ImageOps
    import duckdb,external_cache as cache
    item=read(records/'panelcache/ready.json')['items'][j]
    meta=item['meta']
    assert meta['orientation_rule']=='display'
    with duckdb.connect(':memory:')as c:
        c.execute('SET threads=1')
        [(b,)]=c.execute('SELECT image.bytes FROM read_parquet(?) WHERE image_id=?',[str(provider/(meta['shard']+'.parquet')),int(meta['uid'].split('/')[1])]).fetchall()
    assert sha(b)==meta['file_sha256']
    with Image.open(io.BytesIO(b))as im:rgb=np.array(ImageOps.exif_transpose(im).convert('RGB'))
    assert sha(str((rgb.shape[1],rgb.shape[0])).encode()+rgb.tobytes())==meta['pixel_sha256']
    return cache.make_tiles(rgb)
def compare(states,records,number,images,device,strict):
    sys.path[:0]=[str(records/'core'),str(records/'studyA/core'),str(records)]
    ids=read(HERE/'data/cases.json')
    checks=read(HERE/'data/case_check.json')
    for r,y in zip(ids,checks,strict=True):
        assert r['uid']==y['uid']
        if number and r['uid']!='cif/'+str(number):continue
        i=r['zero_index']
        if images is None:
            f=records/'panelcache'/('%05d'%(i+1))/'tiles.npy'
            assert sha(f.read_bytes())==read(records/'panelcache/ready.json')['items'][i]['rgb_tiles']
            tiles=np.load(f,allow_pickle=False)
        else:tiles=photograph(records,images,i)
        for nm,v in states.items():
            pred=predict(tiles,v,device)
            h=sha(pred.tobytes());ref=y['sha256'][ARMS[nm]]
            print(r['uid'],nm,'matches recorded tile scores'if h==ref else 'floating-point values differ',h,flush=True)
            if h!=ref:
                f=HERE/'tiles'/('cracktree260_0_'+ARMS[nm]+'_%03d.npz'%i)
                if f.is_file():
                    with np.load(f,allow_pickle=False)as saved:orig=saved['scoretiles']
                    assert sha(orig.tobytes())==ref
                    print('absolute error (max, mean)',np.max(abs(pred-orig)),np.mean(abs(pred-orig)),flush=True)
                    from external_eval import restore
                    info=read(records/'panelcache/ready.json')['items'][i]['meta']
                    shape=(info['height'],info['width'])
                    old=restore(shape,orig)>=r['t']
                    new=restore(shape,pred)>=r['t']
                    print('mask changes, all positions',int((new!=old).sum()),old.size,flush=True)
                if strict:raise RuntimeError('Score tensors differ. Inspect device and library versions.')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','predict','export'])
    p.add_argument('models',type=Path)
    p.add_argument('--records',type=Path)
    p.add_argument('--images',type=Path,help='Original test parquet directory. Omit only on a local project with the original tile cache.')
    p.add_argument('--image-id',type=int,choices=[0,26,56,276,1474],default=26,help='0 selects all four')
    p.add_argument('--device',choices=['cuda','cpu'],default='cpu')
    p.add_argument('--strict',action='store_true')
    a=p.parse_args()
    if a.action=='export':return export(a.records,a.models)
    models=checked_models(a.models,a.records)
    if a.action=='predict':compare(models,a.records,a.image_id,a.images,a.device,a.strict)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O')
    main()
