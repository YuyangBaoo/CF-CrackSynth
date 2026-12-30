"""Two independent checks of the pointwise threshold identity.
Default: integer arithmetic on toy assignments, including ties.
Optional: two reproduced training pairs and the released example models.
No optimization, test labels or parameter selection.
"""
import itertools, sys, math
from pathlib import Path

def enumeration():
    # Scores lie on a grid of twentieths and the core shift is 4/20.
    examples = [
        ([0], [20]),
        ([5, 5], [9, 9]),
        ([16, 19, 20], [2, 3, 20]),
        ([0, 2, 10, 10, 20], [4, 6, 14, 15, 19]),
        ([0, 0, 1, 5, 15, 20], [20, 12, 8, 4, 3, 0]),
        ([1, 3, 2, 4], [15, 17, 16, 18]),
    ]
    tested = 0
    for q, p in examples:
        n = len(q)
        for core in [False, True]:
            a = [x + 4*int(core) for x in q]
            factor = 1 if core else 2
            cost = (lambda x,y:max(0, x-y)) if core else (lambda x,y:abs(x-y))
            product = sum(cost(x, y) for x in a for y in p)
            total = 0
            ips = []
            for b in itertools.permutations(p):
                observed = sum(cost(x, y) for x, y in zip(a, b))
                total += observed
                # These counts integrate the empirical excess exactly.
                area = 0
                for t in range(20):
                    left = sum(x>t for x in a)
                    right = sum(y>t for y in b)
                    both = sum(min(x,y)>t for x,y in zip(a,b))
                    area += n*both - left*right
                assert product - n*observed == factor*area
                tested += 1
                ips.append(observed)
            assert n*total == math.factorial(n)*product
            for reverse, endpoint in ((False,min),(True,max)):
                actual = sum(cost(x,y) for x,y in zip(sorted(a),sorted(p,reverse=reverse)))
                assert actual == endpoint(ips)
    print('Exact threshold, permutation mean and extremum checks:',tested,'assignments.')

def real(q, p, core):
    """Compare threshold integration with a sorted margin/absolute cost calculation."""
    import numpy as np
    a = q.astype('float64') + (.20 if core else 0.)
    b = p.astype('float64')
    n = len(a)
    assert n == len(b) and n>0
    # On [t_j, t_{j+1}), tails are constant. Values above 1 add no covariance.
    cuts = np.unique(np.clip(np.r_[a,b,0.,1.],0,1))
    def prob(z):
        return 1. - np.searchsorted(np.sort(z),cuts[:-1],side='right') / n
    excess = prob(np.minimum(a,b)) - prob(a)*prob(b)
    integrated = float(np.diff(cuts) @ excess)
    # Independently compute the penalty using the actual score pairs and all partners.
    bp = np.sort(b)
    prefix = np.r_[0.,np.cumsum(bp)]
    k = np.searchsorted(bp,a)
    lower = (a*k-prefix[k])/n
    upper = (prefix[-1]-prefix[k]-a*(n-k))/n
    random = float(np.mean(lower if core else lower+upper))
    matched = float(np.mean(np.maximum(a-b,0)if core else np.abs(a-b)))
    discrepancy = abs(random-matched-(1 if core else 2)*integrated)
    assert discrepancy < 1e-10,discrepancy
    return n,integrated,random,matched,discrepancy

def cases(records, models, folder):
    import numpy as np, csv, hashlib
    from example_models import predict, checked_models
    keys = ('images','core','support','nuisance','placement','edge')
    params = checked_models(models,records)
    with (Path(__file__).parent/'data/external_pairs.csv').open(encoding='utf-8-sig',newline='')as f:
        expected = {int(r['number']):r['fingerprint']for r in csv.DictReader(f) if r['bank']=='C/cracktree260'}
    errors = []
    for number in (50,15):
        with np.load(folder/str(number)/'training_arrays.npz',allow_pickle=False)as inp:
            assert hashlib.sha256(b''.join(inp[k].tobytes()for k in keys)).hexdigest()==expected[number]
            groups = [(False,inp['placement']&~inp['support']),(True,inp['core'])]
            for arm, weights in params.items():
                q,p = predict(inp['images'][:2],weights,'cpu')
                for core,mask in groups:
                    r = real(q[mask],p[mask],core)
                    errors.append(r[-1])
                    print(number,arm,'core'if core else'exterior',*r)
    print('Checked',len(errors),'real score groups. Maximum absolute identity error',max(errors))

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Keep assertions enabled')
    enumeration()
    if len(sys.argv)>1:cases(*map(Path,sys.argv[1:]))
