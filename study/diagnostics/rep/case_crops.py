"""Traceable crops for illustrations only. No crop defines a quantitative endpoint."""
from pathlib import Path
import numpy as np,json,sys
HERE=Path(__file__).resolve().parent
def region(x,y,p,side=608,step=64):
    # A focus window based on annotation, independent of the difference between
    # models. For the unlabelled negative, maximize hard-negative alarms.
    a=(y&7)>0
    valid=y<8
    h,w=y.shape
    assert h>=side and w>=side
    if a.any():
        # Centerline length in each window. Prevent a large labelled area
        # overwhelming isolated fine traces, which one would otherwise miss.
        from skimage.morphology import skeletonize
        v=skeletonize(a)
        criterion='most reference skeleton pixels'
    else:
        v=p[0]&valid
        criterion='most hard-negative predicted positives'
    coords=lambda n:sorted(set(list(range(0,n-side+1,step))+[n-side]))
    rows,cols=coords(h),coords(w)
    z=np.zeros((h+1,w+1),np.int32)
    z[1:,1:]=np.cumsum(v,axis=0,dtype=np.int32)
    z[1:,1:]=np.cumsum(z[1:,1:],axis=1,dtype=np.int32)
    def count(j,i):return int(z[j+side,i+side]-z[j,i+side]-z[j+side,i]+z[j,i])
    n,r,c=max((count(j,i),-j,-i)for j in rows for i in cols)
    return dict(x=-c,y=-r,width=side,height=side,count=n,criterion=criterion,step=step)
def main():
    root=Path(sys.argv[1])
    rec=[]
    for k in json.loads((HERE/'data/cases.json').read_text(encoding='utf8')):
        i=k['zero_index']
        with np.load(root/('%03d.npz'%i),allow_pickle=False)as f:
            rgb,y,p=f['rgb'],f['ref'],f['p']
        region_info=region(rgb,y,p)
        sl=np.s_[region_info['y']:region_info['y']+region_info['height'],region_info['x']:region_info['x']+region_info['width']]
        q=(y[sl]&7)>0
        info=[]
        for a in p:
            info.append([int(((a[sl])&q).sum()),int(((a[sl])&(y[sl]==0)).sum()),int((~a[sl]&q).sum())])
        rec.append(dict(index=i,uid=k['uid'],window=region_info,tp_fp_fn=info))
        print(i,region_info['x'],region_info['y'],region_info['count'],info,flush=True)
    f=HERE/'data/regions.json'
    if f.exists():assert json.loads(f.read_text(encoding='utf8'))==rec
    else:f.write_text(json.dumps(rec,indent=1),encoding='utf8')
if __name__=='__main__':main()
