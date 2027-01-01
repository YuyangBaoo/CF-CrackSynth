"""A charged region is payable at its operating level. The control can also pay both charges."""
import numpy as np
from review_rule import field,decide
from scipy.ndimage import label
from review_rule import N8

PRICE=256
RAW=("decoder","self","low_decoder","high_decoder","update","low_update","high_update","review")


def adjusted(value,valid,reference,price=PRICE):
    """Return three level sets for uniform prices p, 2p and charges p + p * extra."""
    ordinary=field(value,valid,None,price)
    twice=field(value,valid,None,2*price)
    robust=np.minimum(ordinary,field(value,valid,reference,2*price))
    assert np.all((twice<=robust)&(robust<=ordinary)&(ordinary<=value))
    assert np.all(twice[valid]>=-32768)
    return tuple(np.maximum(v,-32768).astype('i2') for v in (ordinary,twice,robust))


def levels(decoder,update,valid):
    ref=decoder>=0
    cl,ch,cs=adjusted(decoder,valid,ref)
    ul,uh,us=adjusted(update,valid,ref)
    return np.stack((decoder,cs,cl,ch,update,ul,uh,us))


def at_level(ref,score,valid,t,price=PRICE):
    _,a=decide(score,valid,ref,0,int(t),details=True)
    ok=a["volume"]>=price*(1+a["risk"].astype('i8'))
    return np.r_[False,ok][a["groups"]],a,ok


def public_test():
    rng=np.random.default_rng(131)
    for sample in range(128):
        shape=(12,11)
        old=rng.integers(-2400,2400,size=shape,dtype="i2")
        new=rng.integers(-2400,2400,size=shape,dtype="i2")
        valid=rng.uniform(size=shape)>.2
        candidate=levels(old,new,valid)
        for j in (1,7):
            score=old if j==1 else new
            for t in rng.integers(-3000,3000,size=10):
                a,info,ok=at_level(old>=0,score,valid,t)
                assert np.array_equal(a,(candidate[j]>=t)&valid)
    print("2,560 two-charge operating masks verified")


if __name__=="__main__":
    public_test()
