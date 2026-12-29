import unittest,numpy as np, tempfile,json,torch
from pathlib import Path
import external_cache as ec,external_eval as ee,reviewload as rl,seal3 as sl,trainlab as tl
import cif_full as cf,panel_metrics as pm
class PanelChecks(unittest.TestCase):
 def test_config(self):
    c=sl.cfg()
    self.assertEqual(tl.A,c['historical']['A'])
    self.assertEqual(tl.B,c['historical']['B'])
    self.assertEqual(list(tl.ob.CONTROLS),c['historical']['analytic'])
    self.assertEqual(tl.PANEL+list(tl.ob.EXTERNAL),c['cif']['panel_arms'])
    self.assertEqual(len(sl.order()),195)
    self.assertEqual(len(set(sl.order())),195)
    self.assertTrue(sl.status()['versions'])
 def test_code(self):
    obj=dict(category_id=[1,2,3,4,5,2],iscrowd=[0,0,0,0,0,1],
        segmentation=[[[i,i,i+6,i,i+6,i+6,i,i+6]] for i in range(6)])
    c=ec.encode(obj,19,21)
    p=np.random.default_rng(1).random(c.shape).astype(np.float32)
    hh,dep=ee.hist(c,p,.65)
    for a,keep in zip(hh,[(2,3,4),(2,3),(2,)]):
        y,ok=cf.reference(obj,*c.shape,keep)
        np.testing.assert_array_equal(a,pm.histogram(y,p,ok))
    self.assertEqual(dep[0],(((p>=.65)&(c!=0)&(c<8))).sum())
 def test_bilinear(self):
    gen=np.random.default_rng(301)
    for shape in [(800,520),(1201,1955)]:
        x=gen.integers(256,size=(*shape,3),dtype=np.uint8)
        fun=lambda a:a[...,0].astype(np.float32)/255
        s=cf.reconstruct(x,fun)
        q=ee.restore(x.shape[:2],fun(ec.make_tiles(x)))
        np.testing.assert_array_equal(q,s)
        code=np.zeros(x.shape[:2],np.uint8)
        code[32:71,40:83]=1
        crops,c=ec.crop_audit(x,code,'abc')
        self.assertEqual(c.shape,(256,256))
        self.assertEqual(crops.shape,(256,256,3))
 def test_counts(self):
    gen=np.random.default_rng(312)
    y=gen.integers(9,size=(367,297),dtype=np.uint8)
    p=gen.integers(65536,size=y.shape).astype(np.float32)/65535
    hh,op=ee.hist(y,p,.5)
    for a,bits in zip(hh,(7,3,1)):
        g=(y&bits)>0
        np.testing.assert_array_equal(a,pm.histogram(g,p,(y==0)|g))
 def test_review(self):
    p=np.zeros((3,256,256),np.float32)
    p[1]=np.random.default_rng(11).random(p.shape[1:])
    np.testing.assert_array_equal(rl.scores_batch(p),np.stack([rl.cell_scores(x) for x in p]))
    y=(p>.8).reshape(3,16,16,16,16).sum((2,4))
    r=rl.assess(rl.scores_batch(p),y)
    self.assertEqual(r['5']['cards'],15);self.assertEqual(r['5']['cards_on_empty_parents'],0)
    a=np.ones((951,1335),np.float32)
    s,z=rl.bins(a)
    self.assertEqual(s.sum(),a.size);self.assertEqual(z.sum(),a.size)
    self.assertTrue(np.all(rl.cell_scores(a)==1))
 def test_summary(self):
    gen=np.random.default_rng(75);codes=[gen.integers(9,size=(70,80),dtype=np.uint8) for _ in range(9)]
    stats=[ee.hist(y,gen.random(y.shape,dtype='float32'),.6) for y in codes]
    info={'cards':np.stack([rl.bins((y&7)>0)[0] for y in codes]),
          'valid':np.stack([rl.bins(y!=8)[0] for y in codes]),
          'groups':{'uid':list(map(str,range(9))),'shard':[str(k%2) for k in range(9)],'site_group':['']*9}}
    rec=dict(source='crack500',seed=0,arm='anchor',model='demo',cal=dict(threshold=.6))
    with tempfile.TemporaryDirectory() as d:
        loc=Path(d)/'demo.json'
        ee.summarize(loc,rec,[a[0][0] for a in stats],np.sum([a[0][1:] for a in stats],0,dtype=np.int64),
             [a[1] for a in stats],gen.random((9,16,16)),info,False)
        j=sl.read(loc)
        self.assertEqual(j['usable']['uid'],10000)
        self.assertEqual(j['usable']['shard'],2000)
if __name__=='__main__':unittest.main()
