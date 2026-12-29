import unittest
import numpy as np
from metrics_ref import at_fpr
from paired_roc import _recall,_prepare,paired

class TestROC(unittest.TestCase):
    def test_exact_resampling(self):
        rng=np.random.default_rng(59)
        a={k:([1,0,1,0,0,1,0],rng.integers(0,10,size=7)/10) for k in range(5)}
        w=rng.multinomial(5,[.2]*5,size=40)
        for q in [0,.01,.05,.11,.25,.5,.92]:
            ans=_recall(_prepare(a,list(a)),w,q)
            for row,x in zip(w,ans):
                z=[a[k] for k in np.repeat(np.arange(5),row)]
                g,p=zip(*z)
                self.assertAlmostEqual(float(x),at_fpr(np.array(g),np.array(p),q)['recall'])
    def test_paired(self):
        rng=np.random.default_rng(9187)
        a={k:([1,0,1,0],rng.random(4)) for k in ['a','b','c','d','e']}
        b={k:(g,s**3) for k,(g,s) in a.items()}
        u={'method':{i:a for i in range(3)},'same_views':{i:b for i in range(3)}}
        res=paired(u,['same_views'],'method',draws=50)
        for v in res['comparisons']['same_views']['ci975']:self.assertAlmostEqual(v,0.)
        b['a']=([0,0,1,0],b['a'][1])
        with self.assertRaises(ValueError):paired(u,['same_views'],'method',draws=50)
    def test_all_ties(self):
        a={k:([1,0,1,0],np.ones(4)*.5) for k in [0,1]}
        b={k:([1,0,1,0],np.array([1,0,1,0])) for k in [0,1]}
        r=paired({'n':{0:b},'h':{0:a}},['h'],'n',draws=50)
        self.assertAlmostEqual(r['comparisons']['h']['delta'],.99)

if __name__=='__main__':unittest.main()
