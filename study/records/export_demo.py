"""Export the locked P readout as two CPU graphs per call, never as a new fit.
Torch 2.8 legacy exporter, ONNX 1.17 and opset 17. Runs entirely from A weights.
"""
import os,sys,json,math,hashlib,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
if os.environ.get('CP_ONNX'):sys.path.insert(0,os.environ['CP_ONNX'])
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import anchors,material as m,ridge,scalecheck as sc,observer as ob,startup
from protocol_checks import fingerprint
import onnx
class FrozenPyramid(nn.Module):
    def __init__(self,net):
        super().__init__();self.net=net
    def forward(self,x):
        results=[]
        for k in (1,2,4):
            # Integer divisors reproduce area interpolation.
            logits=self.net(x if k==1 else F.avg_pool2d(x,k,k))
            results.append(logits if k==1 else F.interpolate(logits,size=(256,256),mode='bilinear',align_corners=False))
        anchor=results[0].sigmoid()
        out=(torch.cat(results,1)/5.).clamp(-5,5)
        return anchor,torch.cat([out,out.amax(1,True)],1)
class FixedPhoto(nn.Module):
    def __init__(self,t):
        super().__init__()
        self.t=t
        self.register_buffer('strips',ridge.axis_kernel(2,'cpu'))
    def scan(self,g,idx,normalized=False):
        k=2**idx
        y=F.avg_pool2d(g,k) if k>1 else g
        z=F.conv2d(F.pad(y,(4,4,4,4),mode='reflect'),self.strips)
        f,l,r=z.reshape(1,6,3,256//k,256//k).unbind(2)
        v=(torch.minimum(l,r)-f).amax(1,True).clamp_min(0.)
        if normalized:
            s=(sc.smooth(y*y,13)-sc.smooth(y,13)**2).clamp_min(.0004).sqrt()
            v=torch.cat([v,v/s],1)
        return F.interpolate(v,size=(256,256),mode='bilinear',align_corners=False) if k>1 else v
    def forward(self,x,q,w,b):
        t=self.t
        rag=[min(4,max(0,t+j)) for j in (-1,0,1)]
        g=x.mean(1,True)
        vals={k:self.scan(g,k,k==t) for k in sorted(set(rag))}
        v=vals[t][:,:1];nv=vals[t][:,1:]
        tri=torch.cat([vals[i][:,:1] for i in rag],1)
        win=min(63,2**(t+3)-1)
        avg=sc.smooth(g,win)
        sd=(sc.smooth(g*g,win)-avg.square()).clamp_min(.0004).sqrt()
        phi=torch.cat([v,tri.mean(1,True),nv,tri[:,2:3],tri[:,0:1],1-g,avg-g,
                       ((avg-g)/sd).clamp(-5,5),sc.smooth(avg-g,2*(2**t//2)+1),q],1)
        return (phi.permute(0,2,3,1)@w.T+b).sigmoid().permute(0,3,1,2)
def chart():
    """Numerical QA image. Programmatic test pattern, no provider pixels."""
    u,v=np.meshgrid(np.arange(256,dtype=float),np.arange(256,dtype=float))
    rng=np.random.default_rng(823)
    road=167+13*np.cos(v/32.)+5*np.sin(u/8.)+5*rng.standard_normal(u.shape)
    for dist,w,alpha in [(u-(79+.31*v+2.3*np.sin(v/6)+np.sin(v/9)*6.),1.6,.37),
            (v-186.,2.1,.4), (v-67.-.93*(u-101),.8,.09)]:
        road*=1-alpha*np.exp(-.5*(dist/w)**2)
    return np.rint(np.clip(np.stack([road+3,road,road-6],2),0,255)).astype('uint8')
def graph(module,inputs,names,outputs,file):
    if not file.exists():
        tmp=file.with_suffix('.new')
        torch.onnx.export(module.eval(),inputs,str(tmp),export_params=True,opset_version=17,dynamo=False,
            input_names=names,output_names=outputs,do_constant_folding=False,verbose=False)
        onnx.checker.check_model(str(tmp))
        tmp.replace(file)
    return dict(sha256=fingerprint(file),bytes=file.stat().st_size)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('anchors',type=Path);ap.add_argument('out',type=Path)
    ap.add_argument('--first',action='store_true')
    a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(0)
    d=a.out;d.mkdir(parents=True,exist_ok=True)
    x=m.image_tensor(chart()[None],'cpu')
    reports={};io={};inputs={'rgb':x.numpy()}
    models=[(s,k) for s in m.D for k in range(3)]
    for no,(s,k) in enumerate(models[:1] if a.first else models):
        state,meta=startup.load(a.anchors/s/str(k))
        net=m.model();net.load_state_dict(state,strict=True);net.eval().requires_grad_(False)
        pyr=FrozenPyramid(net).eval()
        with torch.no_grad():
            orig,q=pyr(x)
            raw=net(x).sigmoid()
            qq=(sc.multiscale(net,x)/5).clamp(-5,5)
            expected=torch.cat([qq,qq.amax(1,True)],1)
            diff=float((q-expected).abs().max())
            assert torch.equal(raw,orig) and diff<2e-5
            if no==0:
                inputs['channels']=q.numpy()
                w=torch.tensor([[3.,2.,.04,.1,.1,.5,1.6,.02,1.28,.2,.2,.1,.1]])
                b=torch.tensor([-.75])
                inputs.update(weights=w.numpy(),bias=b.numpy())
                for t in range(5):
                    op=FixedPhoto(t).eval()
                    score=op(x,q,w,b)
                    ref=(ob.basis(net,x,t).permute(0,2,3,1)@w.T+b).sigmoid().permute(0,3,1,2)
                    assert (score-ref).abs().max().item()<2e-5
                    inputs[f'photo{t}']=ref.numpy()
                    name=f'channels{t}.onnx'
                    io[name]=graph(op,(x,q,w,b),['rgb','channels','weights','bias'],['response'],d/name)
            name=f'unet_{s}_{k}.onnx'
            io[name]=graph(pyr,(x,),['rgb'],['source','channels'],d/name)
            io[name].update(model=meta['sha256'],source=s,seed=k,peak_pyramid_error=diff)
            reports[f'{s}_{k}_anchor']=raw.numpy()
            reports[f'{s}_{k}_channels']=expected.numpy()
            print(s,k,'exported',io[name]['bytes'],diff,flush=True)
        del state,net,pyr
    meta=dict(files=io,torch=str(torch.__version__),onnx=onnx.__version__,script=fingerprint(__file__),opset=17)
    label='one' if a.first else 'all'
    with (d/(label+'.json')).open('x') as f:json.dump(meta,f,indent=1)
    np.savez_compressed(d/(label+'_reference.npz'),**inputs,**reports)
if __name__=='__main__':main()
