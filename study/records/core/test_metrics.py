import unittest
import numpy as np
import metrics_ref as m
from scipy.optimize import linear_sum_assignment

class TestMetrics(unittest.TestCase):
    def test_nonoverlap_smoothing(self):
        p=np.zeros((128,128),bool)
        p[14:114,30]=1
        g=np.roll(p,50,axis=1)
        c=m.centerline_match(p,g); b=m.boundary_match(p,g)
        self.assertEqual((c['n_pred'],b['n_pred']),(100,302))
        self.assertEqual((c['cldice'],b['f1']),(0,0))
        e=1e-8
        def legacy(n):
            q=e/(n+e)
            return (2*q*q+e)/(2*q+e)
        self.assertAlmostEqual(legacy(100),.98039215687)
        self.assertAlmostEqual(legacy(302),.99342105263)
        self.assertEqual(m.centerline_match(p,p)['cldice'],1.)
        self.assertTrue(np.isnan(m.centerline_match(p&0,p&0)['cldice']))
        self.assertEqual(m.centerline_match(p&0,g)['cldice'],0)
    def test_boundary_directions(self):
        p=np.zeros((16,16),bool);g=p.copy()
        p[3:13,8]=1;g[5:8,8]=1
        d=m.boundary_match(p,g)
        self.assertEqual((d['n_pred'],d['n_gt'],d['matched_pred'],d['matched_gt']),(32,11,23,11))
        self.assertAlmostEqual(d['f1'],.8363636363636363)
        self.assertAlmostEqual(m.boundary_match(g,p)['f1'],d['f1'])
        self.assertGreater(d['matched_pred']/d['n_gt'],1) # legacy bug
        self.assertAlmostEqual(m.boundary_match(p,p,0)['f1'],1)
    def test_empty(self):
        p=np.zeros((12,12),bool);g=p.copy();g[5,3]=1
        self.assertTrue(np.isnan(m.boundary_match(p,p)['f1']))
        self.assertEqual(m.boundary_match(p,g)['f1'],0)
        self.assertTrue(np.isnan(m.pixel_operating_point(g,p,.5)['precision']))
        with self.assertRaises(ValueError): m.at_fpr(p,p,.1)
        with self.assertRaises(ValueError): m.at_fpr(~p,p,.1)
        with self.assertRaises(ValueError): m.at_fpr([1,0],[1,float('nan')])
    def test_monotone(self):
        rng=np.random.default_rng(20261228)
        g=rng.integers(2,size=(10,10))
        s=rng.uniform(size=g.shape)
        a=m.at_fpr(g,s,.01); b=m.at_fpr(g,s**3,.01)
        for k in ('ap','recall','precision','achieved_fpr','feasible_recall'):
            self.assertAlmostEqual(a[k],b[k])
        self.assertNotEqual(m.pixel_operating_point(g,s,.5)['fpr'],m.pixel_operating_point(g,s**3,.5)['fpr'])
    def test_ties(self):
        z=m.at_fpr([0,0,1,1],[.5,.5,.5,.5],.25)
        self.assertEqual((z['recall'],z['precision'],z['ap'],z['feasible_recall']),(.25,.5,.5,0))
        self.assertTrue(np.isnan(z['feasible_precision']))
        y=m.at_fpr([1,0,0,1],[4,3,2,1],0)
        self.assertAlmostEqual(y['ap'],.75)
        self.assertAlmostEqual(y['recall'],.5)
        self.assertEqual(m.at_fpr([1,0],[1,0],1)['recall'],1)
    def test_fragment_and_join(self):
        result=m.ranked_froc([(2,[(.9,[0,1]),(.8,[0]),(.7,[1]),(.6,[])])],[0,1,3])
        self.assertEqual(result['curve'],[(0,0,0),(0,.5,1),(0,1,2),(1,1,3),(2,1,4)])
        self.assertFalse(result['summary'][-1]['covered'])
        self.assertEqual(result['summary'][0]['recall'],1)
        self.assertEqual(m.ranked_froc([(1,[]),(0,[(.4,[])])])['curve'][-1],(.5,0,.5))
    def test_proposals(self):
        g=np.zeros((32,32),bool);g[2:26,8]=1
        s=g*.8;s[2:26,28]=.65
        r=m.component_candidates(s,g,.5)
        self.assertEqual(r[0],1)
        self.assertEqual(m.ranked_froc([r])['curve'][-1],(1.,1.,2.))
        a=m.ranked_froc([(1,[(.5,[0]),(.5,[])])],budgets=[0,1])
        self.assertEqual(a['summary'][0]['recall'],0)
        self.assertEqual(a['summary'][1]['recall'],1)
    def test_matching_random(self):
        rng=np.random.default_rng(421)
        for _ in range(60):
            arr=rng.random((9,7))<.35
            props=[(float(10-i),np.flatnonzero(a).tolist()) for i,a in enumerate(arr)]
            pts=m.ranked_froc([(7,props)])['curve']
            for i in range(1,10):
                r,c=linear_sum_assignment(-arr[:i].astype(int))
                hits=int(arr[r,c].sum())
                self.assertAlmostEqual(pts[i][1],hits/7)
                self.assertEqual(pts[i][0],i-hits)
if __name__=='__main__': unittest.main()
