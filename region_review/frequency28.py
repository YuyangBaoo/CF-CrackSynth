"""Train on the exact source bank, removing only the sign assignment from point pooling."""
from pathlib import Path
from itertools import permutations
import argparse
import numpy as np
import torch
from point_checks import fit,context_fit,priors
from point_checks.files import file_sha,verify,read,save
from point_checks.network import signs,pool

DEST=Path("frequency")


def totals(w,t,valid):
    off=~torch.eye(t.size(1),dtype=torch.bool,device=t.device)[None,:,:]
    other=off&valid[:,None,:]
    count=torch.bmm(other.to(t.dtype),signs(t))
    ratios=count/other.sum(-1,keepdim=True).clamp_min(1)
    mass=(w*other[...,None]).sum(2)
    return mass[...,None]*ratios[...,None,:]


class Frequency(context_fit.Conditional):
    def measured(self,x,t,d,valid):
        w=self.weights(x,x,d,valid)
        return (self.final(x,totals(w,t,valid)),)


def check():
    torch.manual_seed(123)
    w=torch.rand((1,6,6,6),dtype=torch.float64)
    t=torch.tensor([[1.,0.,1.,0.,0.,1.]],dtype=w.dtype)
    valid=torch.tensor([[1,1,1,1,1,0]],dtype=torch.bool)
    calc=totals(w,t,valid)
    for j in range(6):
        ix=[i for i in range(5)if i!=j]
        values=[pool(w[:,j:j+1,ix,:],signs(t[:,list(order)]))for order in permutations(ix)]
        torch.testing.assert_close(calc[:,j:j+1],torch.stack(values).mean(0),rtol=1e-12,atol=1e-12)
        changed=t.clone()
        changed[:,j]=1.-t[:,j]
        torch.testing.assert_close(calc[:,j],totals(w,changed,valid)[:,j],rtol=0,atol=0)
    assert not totals(w,t,torch.zeros_like(valid)).any()
    print("Six leave-one-out positions and empty input verified")


def train(seed):
    fit.setup(seed)
    q=context_fit.bank(Path("wide"),Path("contexts"),seed)
    net,log=context_fit.train(q,"return",seed,builder=Frequency)
    size=sum(x.numel()for x in net.parameters())
    assert size==5917 and torch.isfinite(torch.tensor(log)).all()
    DEST.mkdir(exist_ok=True)
    path=DEST/f"frequency_{seed}.pt"
    assert not path.exists()
    torch.save(net.state_dict(),path)
    save(path.with_suffix(".json"),dict(seed=seed,steps=context_fit.STEPS,parameters=size,
           loss=log.tolist(),sha256=file_sha(path),state=priors.state_digest(net.state_dict())))
    print(path,file_sha(path),float(log[-100:].mean()),flush=True)


def restore(seed):
    p=DEST/f"frequency_{seed}.pt"
    m=read(p.with_suffix(".json"))
    assert m["seed"]==seed and m["parameters"]==5917 and m["steps"]==2300
    verify(p,m["sha256"])
    net=Frequency("return")
    net.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    assert m["state"]==priors.state_digest(net.state_dict())
    return net.eval().requires_grad_(False).to("cuda")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("seeds",type=int,nargs="*")
    p.add_argument("--verify",action="store_true")
    a=p.parse_args()
    check()
    if a.verify:
        lines=Path("bank28.sha256").read_text().splitlines()
        assert len(lines)==378
        for line in lines:
            code,file=line.split()
            verify(file,code)
        print("All 378 inputs verified.")
    for seed in a.seeds:
        train(seed)
        restore(seed)
