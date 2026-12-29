import numpy as np, unittest
import torch
import metrics_ref as ref,fastscore as fs,observer as ob
class TestDesign(unittest.TestCase):
    def test_sorted(self):
        rng=np.random.default_rng(703)
        for d in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
            for n in (71,100,2121,20533,300001):
                y=rng.random(n)<.123;y[:2]=[0,1]
                for p in [rng.random(n,dtype=np.float32),rng.integers(4,size=n).astype('float32'),np.full(n,.5)]:
                    z=fs.metrics(y,p,d)
                    for v in (.005,.01,.02):
                        c=ref.at_fpr(y,p,v)
                        self.assertAlmostEqual(z['ap'],c['ap'],12)
                        for k in ('precision','recall','achieved_fpr','feasible_recall','tie_fraction'):
                            self.assertAlmostEqual(z['budgets'][str(v)][k],c[k],12)
    def test_mean(self):
        rng=np.random.default_rng(104)
        p=rng.normal(size=(8192,13))
        n=rng.normal(size=(8192,13))
        u=rng.normal(size=(16000,13))
        p=n+p*.1+np.abs(rng.normal(size=13))
        w=ob.response(p,n,u,'probe')
        self.assertTrue((w>=0).all() and np.any(w>0))
        for _ in range(11):
            b=n[rng.permutation(len(n))]
            np.testing.assert_allclose(ob.response(p,b,u,'probe'),w,atol=1.e-9)
        self.assertGreater(np.linalg.norm(ob.response(p,n,u,'angular')-ob.response(p,n,u,'permuted')),1.e-5)
    def test_negative_control(self):
        rng=np.random.default_rng(801)
        x=rng.normal(size=(8192,13))
        u=rng.normal(size=(16000,13))
        z=ob.response(x,x,u,'probe')
        self.assertTrue((z==0).all())
        self.assertTrue(ob.spec(u,z)['fallback'])
    def test_finite_variance(self):
        import itertools
        a=np.array([1.,4.,-2.,7.,8.]);b=np.array([2.,0.,-2.,1.,4.])
        brute=np.mean([np.var(a-r,ddof=1) for r in itertools.permutations(b)])
        self.assertAlmostEqual(brute,a.var(ddof=1)+b.var(ddof=1),12)
if __name__=='__main__':unittest.main()
