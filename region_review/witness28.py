"""Check an explicit maximizer of the additional-false-region count, including mergers."""
from itertools import product
import numpy as np
from scipy.ndimage import label
from review_rule import N8,exposure


def witness(c,number,labels,used):
    extra=exposure(c,labels,number)
    return ~np.r_[False,extra&used][labels]


def false_parts(parts,n,truth):
    hits=np.unique(parts[truth])
    return n-int((hits>0).sum())


def empty_inside(c,number,labels,used):
    covered=np.r_[False,used][labels]
    return c&~covered


def check():
    # C has two components and their union plus a bridge becomes one region.
    c=np.array([[1,0,1]],bool)
    proposal=np.ones_like(c)
    assert label(c,N8)[1]==2
    assert label(proposal,N8)[1]==1
    assert exposure(c,*label(proposal,N8)).tolist()==[False]
    grid=(np.arange(64)[:,None]>>np.arange(6)&1).astype(bool).reshape(-1,2,3)
    parts=[label(a,N8)for a in grid]
    all_errors=np.array([[false_parts(*p,y)for y in grid]for p in parts])
    witnesses=old_fails=0
    for i,control in enumerate(grid):
        for lab,n in parts:
            for flags in product([False,True],repeat=n):
                use=np.asarray(flags,bool)
                chosen=np.r_[False,use][lab]
                ix=int((chosen.ravel()*(1<<np.arange(6))).sum())
                z=all_errors[ix]-all_errors[i]
                pred=exposure(control,lab,n)[use].sum()
                assert z.max()==pred
                for fn in (witness,empty_inside):
                    y=fn(control,n,lab,use)
                    u=int((y.ravel()*(1<<np.arange(6))).sum())
                    if fn is witness:
                        assert all_errors[i,u]==0 and z[u]==pred
                        witnesses+=1
                    elif z[u]!=pred:old_fails+=1
    print("Corrected maximizers",witnesses,"of",9280)
    print("Maximizers missed by the original construction",old_fails)
    assert witnesses==9280 and old_fails>0
    return old_fails


def random_test():
    rng=np.random.default_rng(1703)
    for j in range(4096):
        shape=tuple(rng.integers(1,54,size=2))
        valid=rng.random(shape)>.17
        c=(rng.random(shape)<rng.random())&valid
        z=(rng.random(shape)<rng.random())&valid
        lab,n=label(z,N8)
        used=rng.random(n)<rng.random()
        chosen=np.r_[False,used][lab]
        y=witness(c,n,lab,used)&valid
        assert false_parts(*label(c,N8),y)==0
        assert false_parts(*label(chosen,N8),y)==exposure(c,lab,n)[used].sum()
    print("Verified",j+1,"irregular domains")


if __name__=="__main__":
    check()
    random_test()
