"""Enumerate attainable errors and compare the sweep with direct thresholding."""
from itertools import product
import sys
import numpy as np
from scipy.ndimage import label
from review_rule import exposure,field,decide,N8


def exhaustive():
    # Every pair of binary masks, and every reference subset, on six cells.
    masks=(np.arange(64)[:,None]>>np.arange(6)&1).astype(bool).reshape(-1,2,3)
    parts=[label(a,N8)for a in masks]
    def count(p):
        a,n=p
        return sum([np.all(~masks[:,a==i],1)for i in range(1,n+1)],np.zeros(len(masks),int))
    errors=np.array(list(map(count,parts)))
    tests=choices=0
    for i,old in enumerate(masks):
        for j,(reg,n) in enumerate(parts):
            costs=exposure(old,reg,n)
            for selected in product([False,True],repeat=n):
                arr=np.r_[False,np.asarray(selected,bool)]
                code=(arr[reg].ravel()*(1<<np.arange(6))).sum()
                predicted=costs[arr[1:]].sum()
                assert predicted==np.max(errors[code]-errors[i])
                choices+=1
            tests+=1
    print(tests,"pairs",choices,"component selections",choices*64,"reference comparisons",flush=True)


def randomized(fast=False):
    rng=np.random.default_rng(21081)
    for item in range(128 if fast else 500):
        shape=tuple(rng.integers(1,12,2))
        if item%2:
            v=rng.integers(-14,14,size=shape,dtype="i2")
        else:
            v=rng.integers(-32768,32768,size=shape,dtype="i2")
        valid=rng.random(shape)>.13
        old=rng.random(shape)>.45 if item%5 else None
        price=int(rng.choice([0,1,3,7,256,512,1024,90000]))
        output=field(v,valid,old,price)
        assert (output<=v).all() and np.all(output[~valid]==-32769)
        levels=np.unique(np.r_[output.ravel(),output.ravel()+1,v.ravel(),-32768,32767,0])
        for u in levels[(levels>=-32768)&(levels<=32767)]:
            direct=decide(v,valid,old,price,int(u))
            assert np.array_equal(output>=u,direct),(item,u,v,old,valid,output,direct)
    print(item+1,"random inputs, exact agreement",flush=True)


if __name__=="__main__":
    exhaustive()
    if "--numpy" not in sys.argv:
        randomized()
