"""Paired sensitivity to ignoring padded label sites in the identical bank."""
from spatial_check import Path,sys,np,sha,read,rows,stats,table,close,receipt,HERE,SOURCES,H,U,V,scores,base_scores
def masking(root,store,pilot=False):
    src=HERE/'masking'
    files,key=receipt(src,'pilot'if pilot else'run',1 if pilot else 15,'mask_padding.py','code')
    plan=read(src/'plan.json')
    assert set(plan['deps'])=={'padding','spatial_control','spatial_external','correspondence_intervals'}
    assert all(sha(HERE/(k+'.py'))==a for k,a in plan['deps'].items())and sha(root/'freeze.json')==plan['lock']
    c=base_scores(root,'C')
    traces=[];means=[];each=[];profiles=[]
    for s in SOURCES[:1]if pilot else SOURCES:
        original=read(root/'models'/'A'/(s+'_to_cif')/'rank.json')
        audit=read(HERE/'padding'/s/'audit.json')
        assert audit['original_hash']==original['digest']
        for i in range(1 if pilot else 3):
            f=s+'/'+str(i)+'.json'
            assert f in files
            r=read(src/f)
            assert r['plan']==key and r['audit']==audit['original'] and r['bank']==original['digest']
            assert r['source']==s and r['seed']==i
            assert c[s,'cif',i,'anchor']['model']==r['anchor']
            boot=src/s/(str(i)+'.npz')
            assert r['bootstrap']==sha(boot)
            with np.load(boot,allow_pickle=False)as z:
                group={}
                for arm in (H,U,V):
                    old=c[s,'cif',i,arm];new=scores(r['records'][arm])
                    assert old['model']==r['records'][arm]['original']
                    expected=root/'panelresults'/(s+'_'+str(i)+'_'+arm+'.stats.npz')
                    if expected.exists():
                        with np.load(expected,allow_pickle=False)as baseline:assert np.array_equal(baseline['uid'],z['old_'+arm])
                    for k,a in [('old_'+arm,old),(arm,new)]:
                        v=z[k]
                        assert v.shape==(10001,) and np.isfinite(v).all()
                        close(a['r1'],v[0])
                        group[k]=v
                    each.append(dict(source=s,seed=i,arm=arm,original=old['r1'],masked=new['r1'],effect=new['r1']-old['r1'],
                       p1=new['p1'],ap=new['ap'],model=new['model']))
                traces.append((s,group))
    def contrasts(scope,records):
        for a,b in [(V,H),(U,H),(V,U)]:
            a0=np.mean([r['old_'+a]-r['old_'+b]for r in records],axis=0)
            a1=np.mean([r[a]-r[b]for r in records],axis=0)
            res=dict(source=scope,first=a,second=b,n=len(records))
            for k,v in [('original',a0),('masked',a1),('change',a1-a0)]:
                res[k]=v[0]
                res[k+'_lo95'],res[k+'_hi95']=np.quantile(v[1:],[.025,.975])
            yield res
    for scope in ['all']+list(dict.fromkeys(r[0]for r in traces)):
        records=[r[1]for r in traces if scope=='all'or r[0]==scope]
        profiles.extend(contrasts(scope,records))
    if not pilot:
        omissions=[]
        for omitted in SOURCES:
            records=[g for s,g in traces if s!=omitted]
            assert len(records)==12
            for result in contrasts(omitted,records):
                result.pop('source')
                omissions.append(dict(omitted=omitted,**result))
        table(store/'masked_omissions.csv',omissions)
    table(store/'masked_by_source.csv',profiles)
    table(store/'masked_fits.csv',each)
    table(store/'masked_means.csv',stats(each,['arm'],['source','seed','model']))
    if not pilot:
        alt=rows(store/'padded_by_source.csv')
        for q in profiles:
            if q['source']=='all':continue
            [a]=[r for r in alt if all(r[k]==q[k]for k in ['source','first','second'])]
            close(a['original'],q['original'])
    print('verified',len(each),'matched models and',len(each)*2*10000,'paired draws')
if __name__=='__main__':
    assert __debug__
    masking(Path(sys.argv[1]),Path(sys.argv[2]),'--pilot'in sys.argv)
