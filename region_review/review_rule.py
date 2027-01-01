"""Worst-case number of extra false regions and its nested operating masks."""
import ctypes
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.ndimage import label

N8=np.ones((3,3),np.uint8)


def exposure(control, labels, n):
    """Each proposal without an entire control region can cost one extra false alarm."""
    old,r=label(control,N8)
    covered=np.bincount(old[labels==0],minlength=r+1)==0
    covered[0]=False
    safe=np.bincount(labels[covered[old]],minlength=n+1)[1:]>0
    return ~safe


def decide(logit,valid,control,price,level,details=False):
    """Direct definition for one operating level. The sum is in units of 1/512 nat."""
    assert logit.ndim==2 and valid.shape==logit.shape and price>=0
    groups,n=label(valid & (logit>=int(level)),N8)
    risk=np.ones(n,bool) if control is None else exposure(valid & control,groups,n)
    volume=np.bincount(groups.ravel(),weights=logit.ravel().astype("i8")-int(level),
                       minlength=n+1)[1:].astype("i8")
    keep=(volume>=int(price))|(~risk)
    mask=np.r_[False,keep][groups]
    if details:
        return mask,dict(groups=groups,risk=risk,keep=keep,volume=volume)
    return mask


@lru_cache(1)
def library():
    fn=ctypes.CDLL(str(Path(__file__).with_name("levels.so").resolve())).opening
    u=ctypes.c_void_p
    fn.argtypes=[ctypes.c_int]*3+[u]*4
    fn.restype=ctypes.c_int
    return fn


def field(logit,valid,control,price):
    """Highest accepted integer level at every site. -32769 means never."""
    assert logit.ndim==2 and valid.shape==logit.shape and logit.dtype==np.int16
    assert int(price)==price and 0<=price<=2**30
    x=np.ascontiguousarray(logit)
    q=np.ascontiguousarray(valid,dtype=np.uint8)
    c=None
    if control is not None:
        assert control.shape==logit.shape
        c=np.ascontiguousarray(control,dtype=np.uint8)
    result=np.empty(x.shape,dtype="i4")
    code=library()(*x.shape,int(price),x.ctypes.data,q.ctypes.data,
                   None if c is None else c.ctypes.data,result.ctypes.data)
    if code!=0:
        raise RuntimeError(f"Opening failed ({code})")
    return result
