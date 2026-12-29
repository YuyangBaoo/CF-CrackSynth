"""Offline regression tests. These generate analytic toy masks. No test shards,
credentials or project images. Run with NumPy, SciPy, Pillow, DuckDB and pycocotools.
The model-specific tests also need PyTorch and scikit-image."""
import unittest,sys,itertools
import numpy as np
import metrics_ref as ref, panel_metrics as pm, cif_full, panel_run, seal

class Offline(unittest.TestCase):
    def test_budget(self):
        g=np.random.default_rng(9187)
        for t in range(4):
            q=g.integers(0,2**16,(8,120)) if t else np.zeros((8,120))
            y=g.random(q.shape)>.8
            h=np.stack([pm.histogram(yi,qi/65535.) for yi,qi in zip(y,q)])
            r=pm.pooled(h.sum(axis=0))
            self.assertAlmostEqual(r['ap'],ref.at_fpr(y,q)['ap'],12)
            for x in [.005,.01,.02]:
                v=pm.cluster_curve(h,list(range(len(q))),draws=40,b=x)
                self.assertAlmostEqual(v[0],ref.at_fpr(y,q,x)['recall'],12)
                w=np.random.default_rng(9187).multinomial(8,np.ones(8)/8,size=40)
                for a,b in zip(v[1:],w):
                    rr=ref.at_fpr(np.repeat(y,b,axis=0),np.repeat(q,b,axis=0),x)
                    self.assertAlmostEqual(rr['recall'],a,11)

    def test_polygons(self):
        y,m=cif_full.reference(dict(category_id=[2,3],segmentation=[[[0.,0.,0.,4.,4.,4.,4.,0.]],[[2.,2.,2.,6.,6.,6.,6.,2.]]],iscrowd=[0,0]),10,10,(2,))
        self.assertEqual((int(y.sum()),int(m.sum())),(16,88))
        self.assertTrue(m[2,2])
        self.assertFalse(m[5,5])
    def test_windows(self):
        for a in ((128,410),(1024,1024),(1025,1920),(1717,3191)):
            p=cif_full.reconstruct(np.full((*a,3),127,np.uint8),lambda x:x[...,0]/255.)
            self.assertEqual(p.shape,a)
            self.assertLess(np.max(np.abs(p-127/255.)),1e-6)
    def test_panel(self):
        m=cif_full.fixed()
        self.assertEqual([sum(s['size'] for s in m[k]) for k in ['train_full','test_full']],[2789397527,4140132423])
        self.assertEqual(len(seal.expected()),105)
        self.assertEqual(len(set(seal.expected())),105)
    def test_synthetic_evaluator(self):
        stream=[]
        for n in [0,1,2]:
            obj=dict(category_id=[2],segmentation=[[[7.,5.,7.,50.,30.,50.,30.,5.]]],iscrowd=[0])
            im=np.zeros((90,120,3),np.uint8)
            im[5:50,7:30]=255
            stream.append((dict(uid=str(n),site_group='g',shard=str(n)),im,obj))
        r,draws=panel_run.one(lambda x:x[...,0]/255.,.5,stream,[x[0] for x in stream])
        self.assertGreater(r['ap'],.7)
        self.assertEqual(len(draws['parent']),2001)
        self.assertNotIn('site',draws)
        for k,v in draws.items():self.assertTrue(np.isfinite(v).all())
    def test_incomplete_seal(self):
        import tempfile, json
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'incomplete.json'
            p.write_text(json.dumps({'stage':'prospective_pretest','scripts':{}}))
            with self.assertRaises(ValueError):seal.validate(p)
try:
    import torch
    import intervention,evaluate,scenes
    has_torch=True
except ImportError:
    has_torch=False
@unittest.skipUnless(has_torch,'need model dependencies')
class Model(unittest.TestCase):
    def test_fast(self):
        rng=np.random.default_rng(9187)
        for i in range(100):
            a=rng.integers(0,2,1312).astype(bool)
            s=rng.random(len(a),dtype='float32')
            if i%2:s=np.round(s,2)
            if i==0:s[:]=.5
            for b in [.005,.01,.02,.5]:
                g0=intervention.at_fpr_fast(a,s,b)
                g1=ref.at_fpr(a,s,b)
                for key in ('recall','precision'):self.assertAlmostEqual(g1[key],g0[key+'_at_fpr_1pct'],10)
    def test_sparse(self):
        rng=np.random.default_rng(30)
        for i in range(12):
            s=rng.random((63,63)); y=rng.random((63,63))>rng.uniform(.65,.99)
            tau=rng.uniform(.3,.85)
            self.assertEqual(evaluate.sparse_candidates(s,y,tau,area=9,gt_area=4),
                             ref.component_candidates(s,y,tau,area=9,gt_area=4))
    def test_domains(self):
        self.assertEqual(scenes.clearance(np.ones((65,65),bool)),32)
        self.assertEqual(scenes.clearance(np.zeros((65,65),bool)),-1)
        v=np.zeros((256,256),np.float32)
        v[15,20]=.9
        self.assertFalse(scenes.safe(v)[15,20])
        g=np.zeros((128,128),bool);g[10:110,20]=True
        u=evaluate.structure(np.roll(g,50,axis=1),g)
        self.assertEqual((u['cldice'],u['bf1']),(0.,0.))
        self.assertGreater(u['old_cldice'],.98)
        self.assertGreater(u['old_bf1'],.99)
    def test_neg(self):
        # This control fails if a positive view is even requested.
        net=torch.nn.Conv2d(3,1,1)
        x=torch.randint(0,255,(3,1,32,32,3),dtype=torch.uint8)
        roi={k:torch.zeros((3,1,32,32),dtype=torch.bool) for k in ('core','placement','support','edge','nuisance','teacher')}
        roi['placement'].fill_(True)
        for arm in ('H','H_edge','plain_negative'):
            net.zero_grad()
            loss=intervention.special(net,x,roi,arm)
            loss.backward()
            self.assertTrue(torch.isfinite(net.weight.grad).all())
if __name__=='__main__':unittest.main(verbosity=2)
