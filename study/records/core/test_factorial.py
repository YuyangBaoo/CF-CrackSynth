import unittest
import torch
from factorial_loss import factorial

class TestFactorial(unittest.TestCase):
    def setUp(self):
        self.c=torch.zeros(2,1,8,8,dtype=torch.bool)
        self.c[:,:,2:6,4]=True
        self.m=self.c | self.c.roll(1,-1)
        self.v=torch.ones_like(self.c)
        self.j=torch.zeros_like(self.c)
        self.j[:,:,:4,:]=True
        self.zeros=[torch.zeros_like(self.c,dtype=torch.float32,requires_grad=True) for _ in range(4)]

    def test_constant_not_optimal(self):
        z=self.zeros
        l,d=factorial(z,self.c,self.m,self.j,self.v)
        self.assertAlmostEqual(float(d['lift']),.10,places=6)
        self.assertEqual(float(d['abs_interaction']),0)
        l.backward()
        self.assertIsNone(z[0].grad)
        self.assertTrue((z[1].grad[self.c]<0).all() and (z[3].grad[self.c]<0).all())
        self.assertTrue((z[1].grad[~self.c]==0).all())
        self.assertTrue((z[2].grad==0).all())

    def test_detach_and_invariance(self):
        z=[(v+(2*self.j if i in (2,3) else 0)).detach().requires_grad_() for i,v in enumerate(self.zeros)]
        loss,log=factorial(z,self.c,self.m,self.j,self.v,w_core=0,w_lift=0)
        loss.backward()
        self.assertGreater(float(log['inv']),0)
        self.assertIsNone(z[0].grad)
        self.assertTrue((z[2].grad[self.j]>0).all())
        self.assertTrue(torch.isfinite(loss))

    def test_link_free_and_support(self):
        z=[u+0.5*int(i==1) for i,u in enumerate(self.zeros)]
        a,d=factorial(z,self.c,self.m,self.j,self.v,linked=False)
        self.assertAlmostEqual(a.item(),.2*d['core'].item(),places=6)
        self.assertGreater(float(d['out']),0)
        self.assertGreater(float(d['abs_interaction']),0)
        with self.assertRaises(ValueError):
            factorial(z,self.c,self.m,self.j,self.c)
        with self.assertRaises(ValueError):
            factorial(z,self.c,self.m,self.j,self.v.float()*.5)

    def test_empty_outside(self):
        a,d=factorial(self.zeros,self.c,self.v,~self.v,self.v)
        self.assertEqual((d['n_j'],float(d['out']),float(d['inv'])),(0,0,0))
        self.assertTrue(torch.isfinite(a))
if __name__=='__main__': unittest.main()
