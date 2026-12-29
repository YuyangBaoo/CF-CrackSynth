"""Four aligned views for a training example. No target ground truth is used.
The only geometry input is an already licensed binary source mask. This is a
proposal, not the legacy V6 renderer. Apply shared crop / photometry to the target
RGB image before this function. Work on the final training grid. NumPy + Pillow.
"""
import numpy as np
from PIL import Image,ImageFilter

def _binary(a,shape=None):
    a=np.asarray(a)
    if a.ndim!=2 or not np.isin(a,[0,1,255]).all() or (shape is not None and a.shape!=shape):
        raise ValueError('expected 2D binary mask of the correct shape')
    return a!=0

def _expand(a,r):
    for _ in range(r):
        b=np.pad(a,1)
        a=a|b[:-2,1:-1]|b[2:,1:-1]|b[1:-1,:-2]|b[1:-1,2:]
    return a

def _clip(x):
    return np.rint(np.clip(x,0,255)).astype(np.uint8)

def _trim(a):
    yy,xx=np.where(a)
    if not len(yy):raise ValueError('empty source mask')
    return a[yy.min():yy.max()+1,xx.min():xx.max()+1]

def _place(v,src,rng,attempts):
    h,w=v.shape
    if min(h,w)<32:raise ValueError('target grid too small')
    if not v.any():raise ValueError('no eligible pixels')
    a=Image.fromarray(_trim(src).astype('uint8')*255)
    a=a.rotate(float(rng.uniform(-180,180)),resample=Image.Resampling.NEAREST,expand=True)
    rot=_trim(np.asarray(a)>0)
    if rng.random()<.5:rot=rot[:,::-1]
    side=round(float(rng.uniform(.20,.58))*min(h,w))
    dims=tuple(max(1,round(d*side/max(rot.shape))) for d in rot.shape[::-1])
    patch=np.asarray(Image.fromarray(rot.astype('uint8')).resize(dims,Image.Resampling.NEAREST))>0
    if patch.sum()<4:raise ValueError('source core too small after scaling')
    ph,pw=patch.shape
    sigma=float(rng.uniform(1.,2.2))
    radius=max(4,int(np.ceil(3*sigma)))
    thickness=int(rng.choice([1,1,2]))
    margin=thickness+radius
    if h-ph<2*margin or w-pw<2*margin:raise ValueError('geometry does not fit the target')
    for _ in range(attempts):
        y=int(rng.integers(margin,h-ph-margin+1))
        x=int(rng.integers(margin,w-pw-margin+1))
        if not v[y:y+ph,x:x+pw][patch].all():continue
        core=np.zeros_like(v)
        core[y:y+ph,x:x+pw]=patch
        core=_expand(core,thickness)
        support=_expand(core,radius)
        if v[support].all():
            return core,support,sigma
    raise ValueError('no valid placement within fixed attempt budget')

def _illumination(shape,rng):
    # Independent stream. A broad, soft, oblique band, not a crack-shaped mask.
    h,w=shape
    y,x=np.mgrid[:h,:w]
    theta=float(rng.uniform(0,np.pi))
    u=((x-(w-1)/2)*np.cos(theta)+(y-(h-1)/2)*np.sin(theta))/min(h,w)
    offset=float(rng.uniform(-.29,.29))
    half=float(rng.uniform(.09,.22))
    penumbra=float(rng.uniform(.025,.085))
    amount=float(rng.uniform(.12,.32))
    a=np.clip((half+penumbra-np.abs(u-offset))/penumbra,0,1)
    light=(1-amount*(3*a*a-2*a*a*a)).astype(np.float32)
    return light,dict(theta=theta,offset=offset,half=half,penumbra=penumbra,amount=amount)

def render(rgb,source_mask,placement,seed,attempts=128):
    """Dict containing images uint8 [4,H,W,3], masks bool [H,W], scalar log.
    View order 00,10,01,11. A ValueError means a QC rejection to record.
    Keep the full log including rejected seeds. Do not select from performance.
    """
    im=np.asarray(rgb)
    if im.dtype!=np.uint8 or im.ndim!=3 or im.shape[2]!=3:raise ValueError('uint8 RGB input required')
    v=_binary(placement,im.shape[:2])
    src=_binary(source_mask)
    geo,pig,shade=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    c,m,sigma=_place(v,src,geo,attempts)
    halo=np.asarray(Image.fromarray(c.astype('uint8')*255).filter(ImageFilter.GaussianBlur(sigma)),np.float32)
    halo=halo/max(float(halo.max()),1.)
    halo[~m]=0
    gain=float(pig.uniform(.4,.68))
    attenuation=float(pig.uniform(.07,.15))
    sd=float(pig.uniform(.5,1.8))
    pert=im.astype(np.float32)*(1.-attenuation*halo[...,None])
    pert[c]*=gain
    pert[m]+=pig.normal(0,sd,size=(int(m.sum()),3))
    x10=_clip(pert)
    light,light_info=_illumination(c.shape,shade)
    x01=_clip(im*light[...,None])
    x11=_clip(x10*light[...,None])
    actual=(x10!=im).any(2)|(x11!=x01).any(2)
    j=(x01!=im).any(2)|(x11!=x10).any(2)
    if (actual&~m).any() or (m&~v).any() or (c&~m).any():raise AssertionError('support violation')
    # The minimum change rule is a proposed QC parameter to freeze with the protocol.
    visible=min(float(np.mean(np.abs(a[c].astype(float)-b[c]))) for a,b in [(x10,im),(x11,x01)])
    if visible<2. or not j.any():raise ValueError('insufficient contrast or invisible shadow')
    log=dict(seed=int(seed),sigma=sigma,gain=gain,attenuation=attenuation,sd=sd,
             core_pixels=int(c.sum()),support_pixels=int(m.sum()),visible=visible,
             nuisance_pixels=int(j.sum()),changed=int(actual.sum()),shadow=light_info)
    return dict(images=np.stack((im,x10,x01,x11)),core=c,support=m,nuisance=j,placement=v,log=log)

def tensors(example,device='cpu'):
    """Example single-scene collation. Apply the training model's common normalization."""
    import torch
    rgb=torch.from_numpy(example['images']).permute(0,3,1,2).to(device=device,dtype=torch.float32)/255
    masks=[torch.as_tensor(example[k],device=device)[None,None] for k in ('core','support','nuisance','placement')]
    return rgb,masks
