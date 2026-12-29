import unittest
import numpy as np
from factorial_views import render

def toy():
    im=np.random.default_rng(513).integers(65,210,size=(128,128,3),dtype=np.uint8)
    src=np.zeros((64,32),bool)
    src[3:60,15:20]=1
    v=np.ones((128,128),bool)
    v[:,:25]=False
    return im,src,v

class TestViews(unittest.TestCase):
    def test_geometry(self):
        im,s,v=toy()
        for seed in range(30):
            e=render(im,s,v,seed)
            a,b,c,d=e['images']
            self.assertTrue(np.array_equal(a,im))
            self.assertTrue(np.array_equal(a[~e['support']],b[~e['support']]))
            self.assertTrue(np.array_equal(c[~e['support']],d[~e['support']]))
            self.assertTrue(np.array_equal(a[~e['nuisance']],c[~e['nuisance']]))
            self.assertTrue(np.array_equal(b[~e['nuisance']],d[~e['nuisance']]))
            self.assertTrue(v[e['support']].all())
            self.assertTrue(e['support'][e['core']].all())
    def test_separate_streams(self):
        im,s,v=toy()
        a=render(im,s,v,52)
        b=render(im,s,v,52)
        self.assertTrue(np.array_equal(a['images'],b['images']))
        self.assertEqual(a['log'],b['log'])
        s[35:39,:19]=True
        c=render(im,s,v,52)
        self.assertTrue(np.array_equal(a['images'][2],c['images'][2]))
        self.assertFalse(np.array_equal(a['core'],c['core']))
    def test_qc(self):
        a,c,v=toy()
        for bad in [(a,c,v&0),(a,c&0,v),(a*0,c,v),(a,c,v.astype(float)*.4)]:
            with self.assertRaises(ValueError):render(*bad,seed=8)
if __name__=='__main__':unittest.main()
