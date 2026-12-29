import torch,numpy as np,unittest
import fastscore as fs,fastregion as fr,cluster,evaluate as old,metrics_ref as ref
class TestAcceleration(unittest.TestCase):
 def test_boundary_bootstrap(self):
    np.random.seed(48)
    for dev in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
     for m,n in [(5,55),(8,302),(19,1037)]:
        keys=[str(a//2) for a in range(m)]
        groups,w=cluster.counts(keys,draws=13,seed=23)
        y=np.random.rand(m,n)<.2
        for p in [np.full((m,n),.4,dtype='float32'),np.random.rand(m,n).astype('float32'),np.random.randint(0,8,(m,n)).astype('float32')]:
            _,boot=fs.metrics(y,p,dev,parents=keys,draws=13,seed=23)
            for a,b in zip(boot,w):
                rep=np.repeat(np.arange(len(keys)),b[groups])
                exact=ref.at_fpr(y[rep],p[rep],.01)['recall']
                self.assertAlmostEqual(a,exact,12)
 def test_region(self):
    torch.set_num_threads(1)
    np.random.seed(2178)
    from scipy.ndimage import gaussian_filter
    y=np.zeros((4,512,512),bool)
    y[:3,0:30,14:27]=1;y[2,:15,86:90]=1;y[1:,:,0:7]=1
    y[1,460:,460:]=1;y[3,300:304,300:302]=1
    ss=np.random.rand(4,256,256).astype('float32')
    ss[0]=.1
    ss[1]=gaussian_filter(ss[1],2)*.20
    ss[2,11:17,:]=.5
    ss[3]=0
    a=old.regions(y,ss)
    b=fr.region(y,ss)
    for k,v in a.items():self.assertEqual(v,b[k])
 def test_shape(self):
    rng=np.random.default_rng(101)
    for a,b in [(0,0),(0,1),(.05,.03),(.22,.6),(1,1),(1,.9)]:
        p=rng.random((96,128))<a;g=rng.random(p.shape)<b
        x=old.structure(p,g)
        v=fr.structure(p,g)
        for k,z in zip(('n_pred','n_gt','tp','dice','cldice','bf1'),v):
            if z is None:self.assertTrue(np.isnan(x[k]))
            else:self.assertAlmostEqual(x[k],z,12)
 def test_readonly_buffers(self):
    q=np.eye(32,dtype=bool)
    q.setflags(write=False)
    self.assertEqual(fr.structure(q,q),[32,32,32,1.,1.,1.])
if __name__=='__main__':unittest.main()
