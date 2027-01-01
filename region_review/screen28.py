"""Early teacher mask for every follow-up image. RGB only."""
from pathlib import Path
import csv,time,sys
import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import binary_dilation
from concurrent.futures import ThreadPoolExecutor
from point_checks import inventory,priors,fit
from point_checks.files import file_sha,save


def sources():
    with Path(priors.__file__).with_name("anchors.csv").open(encoding="utf8",newline="")as f:
        return [a["source"]for a in csv.DictReader(f)if a["seed"]=="0"]


def screen(a):
    s=F.interpolate(torch.as_tensor(a)[None,None],size=(512,512),mode="bilinear",align_corners=False)[0,0].numpy()
    far=~binary_dilation(s>=.10,iterations=5)
    accept=(s<=.05)&far
    return np.packbits(accept.reshape(256,2,256,2).all((1,3)),axis=1)


@torch.inference_mode()
def run(models,key):
    rows,rgb=inventory.load(Path("surveys")/key)
    result=np.zeros((len(rows),5,256,32),dtype="u1")
    t=time.monotonic()
    with ThreadPoolExecutor(4)as pool:
        for j,net in enumerate(models):
            for i in range(0,len(rows),8):
                block=slice(i,i+8)
                im=torch.as_tensor(np.array(rgb[block]),device="cuda").permute(0,3,1,2).contiguous().float().div_(255.)
                score=net(im).sigmoid()
                for axis in ((2,),(3,),(2,3)):
                    score=torch.maximum(score,net(im.flip(axis)).sigmoid().flip(axis))
                result[block,j]=np.stack(list(pool.map(screen,score[:,0].cpu().numpy())))
            print(key,j,len(rows),round(time.monotonic()-t,1),flush=True)
    folder=Path("teacher")
    folder.mkdir(exist_ok=True)
    out=folder/(key+".npz")
    np.savez_compressed(out,names=sources(),binary=result)
    save(out.with_suffix(".json"),dict(digest=file_sha(out),index=file_sha(Path("surveys")/key/"index.json")))
    print(key,file_sha(out),flush=True)


if __name__=="__main__":
    fit.setup(0)
    torch.backends.cudnn.allow_tf32=False
    torch.set_num_threads(1)
    nets=priors.restore(Path("A"),0,"cuda")
    print(sources(),flush=True)
    for k in sys.argv[1:]:run(nets,k)
