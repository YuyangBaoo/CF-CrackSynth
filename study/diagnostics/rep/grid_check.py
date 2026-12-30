"""Tied-set checking and two-order arithmetic for threshold contributions."""
from spatial_check import Path,sys,np,read,sha,HERE,SOURCES,H,U,V,rows,table,stats,close,receipt
ARMS=('anchor',H,U,V)
def outcome(rec,idx,cut):
    k=rec['thresholds'].tolist().index(cut)
    tp,fp=rec['counts'][idx,k].sum(0,dtype=np.int64)
    p=int(rec['npos'].sum());n=int(rec['nneg'].sum())
    assert 0<=tp<=p and 0<=fp<=n and p>0 and n>0
    return dict(r=tp/p,fpr=fp/n,dice_micro=2*tp/(tp+fp+p),output=(tp+fp)/(n+p))
def grid(root,store,pilot=False):
    source=HERE/'grid'
    files,key=receipt(source,'pilot'if pilot else'run',1 if pilot else 135,'grid_thresholds.py','code')
    items=[]
    for series in ('A'if pilot else 'ABD'):
        hist=series!='D'
        branch='B'if series=='B'else'A'
        records=rows(root/'analysis'/series/'model.csv')
        base={(x['source'],x['target'],int(x['seed']),x['arm']):x for x in records if x['branch']==branch}
        sources=SOURCES[:1]if pilot else SOURCES
        for s in sources:
            for t in (SOURCES[1:2]if pilot else SOURCES if hist else ['deepcrack']):
                if s==t:continue
                for i in range(1 if pilot else 3):
                    f=branch+'/'+s+'_to_'+t+'/'+str(i)+'.npz'
                    assert f in files
                    with np.load(source/f,allow_pickle=False)as z:rec=dict(z)
                    assert rec['arms'].tolist()==list(ARMS)
                    assert rec['plan'].item()==key
                    ref=[base[s,t,i,a]for a in ARMS]
                    assert all(x['model']==u for x,u in zip(ref,rec['model'],strict=True))
                    thresholds=rec['primary'].tolist()
                    assert thresholds==[float(x['threshold'])for x in ref]
                    assert (np.diff(rec['counts'].astype(np.int64),axis=1)<=0).all()
                    a=rec['counts']
                    assert (a[:,:,:,0]<=rec['npos']).all()and(a[:,:,:,1]<=rec['nneg']).all()
                    assert (rec['npos']+rec['nneg']==256**2).all()
                    obs={(a,tau):outcome(rec,idx,tau)for idx,a in enumerate(ARMS)for tau in rec['thresholds'].tolist()}
                    cut=dict(zip(ARMS,thresholds))
                    for arm,r in zip(ARMS,ref,strict=True):
                        for k in ['r','fpr','dice_micro']:close(obs[arm,cut[arm]][k],r[k])
                    for a,b in [(V,H),(U,H),(V,U),(V,'anchor'),(H,'anchor')]:
                        x,y=cut[a],cut[b]
                        for metric in ('r','fpr','dice_micro','output'):
                            ax,ay,bx,by=[obs[key][metric]for key in [(a,x),(a,y),(b,x),(b,y)]]
                            score=(ax-bx+ay-by)/2
                            cutoff=(ax-ay+bx-by)/2
                            fixed=obs[a,.5][metric]-obs[b,.5][metric]
                            close(score+cutoff,ax-by)
                            if x==y:assert cutoff==0
                            items.append(dict(series=series,source=s,target=t,seed=i,first=a,second=b,metric=metric,first_threshold=x,
                                second_threshold=y,different=int(x!=y),ax=ax,ay=ay,bx=bx,by=by,observed=ax-by,score=score,cutoff=cutoff,common_half=fixed))
    assert len(items)==(20 if pilot else 2700)
    table(store/'grid_fits.csv',items)
    table(store/'grid.csv',stats(items,['series','first','second','metric'],['source','target','seed']))
    print('Verified',len(files)*4,'fitted models at their source cutoffs and',len(items),'two-order decompositions')
if __name__=='__main__':
    assert __debug__
    grid(Path(sys.argv[1]),Path(sys.argv[2]),'--pilot'in sys.argv)
