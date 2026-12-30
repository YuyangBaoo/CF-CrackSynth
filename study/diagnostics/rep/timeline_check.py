"""Check the order and linkage of internal records. This is not a registration.

Times describe the retained machine records. They do not certify prior human
access. The first panel has an identity check, not a timestamp for its first
test download. No photograph or annotation is read by this script.
"""
from pathlib import Path
from collections import Counter
from datetime import datetime, timedelta
import hashlib, csv, json, sys
def digest(f):
    with f.open('rb')as h:return hashlib.file_digest(h,'sha256').hexdigest()
def read(f):return json.loads(f.read_text(encoding='utf8'))
def write(f,rows):
    with f.open('w',encoding='utf8',newline='')as fp:
        w=csv.DictWriter(fp,fieldnames=rows[0],lineterminator='\n')
        w.writeheader();w.writerows(rows)
def audit(root,out):
    if not __debug__:raise ValueError('Keep assertions enabled')
    events=[]
    def record(series,event,file,stamp='utc',**bind):
        key=root/file
        d=read(key)
        for k,relative in bind.items():
            assert d[k]==digest(root/relative),(file,k)
        date=d[stamp]
        when=datetime.fromisoformat(date)
        assert when.utcoffset()==timedelta()
        if events:assert when>datetime.fromisoformat(events[-1]['utc']),event
        events.append(dict(series=series,event=event,utc=date,file=file,field=stamp,
          sha256=digest(key),checked_links=' | '.join(k+' = '+v for k,v in bind.items())))
        return d
    a='freeze.json';b='deep/freeze.json';e='field/plan.json'
    al='panelcache/identity.json';ac='panelcache/ready.json'
    c=record('C','first CiF model and comparison lock',a)
    assert len(c['models'])==195 and c['selection']['cap']==64 and c['selection']['rho']==1
    screen=record('C','identity check',al,'checked',lock=a)['rows']
    panel=record('C','panel cache ready',ac,'created',lock=a,identity=al)['items']
    record('C','scoring started','panelresults/start.json',lock=a,ready=ac)
    done=record('C','scoring complete','panelresults/complete.json',lock=a)
    assert len(done['runs'])==195
    assert all(digest(root/'panelresults'/key)==h for key,h in done['runs'].items())
    assert len(screen)==len(panel)==480
    assert all(x==y['meta'] and not x['exclude'] for x,y in zip(screen,panel,strict=True))
    assert sum(sum(z['mask_mass'][1:8])>0 for z in panel)==374
    training=record('D','training images available','deep/train_manifest.json')
    assert len(training['selected'])==288
    record('D','replication plan','deep/followup_plan.json')
    freeze=record('D','DeepCrack model and comparison lock',b,plan='deep/followup_plan.json')
    assert len(freeze['contrasts'])==5
    record('D','test request','deep/input_started.json','start',lock=b)
    review=record('D','identity check','deep/test_identity.json','before_labels',lock=b)
    listing=record('D','mask manifest','deep/test_manifest.json',lock=b,index='deep/test_identity.json')
    record('D','scoring started','deep/results/started.json',lock=b,manifest='deep/test_manifest.json')
    complete=record('D','scoring complete','deep/results/complete.json',lock=b,manifest='deep/test_manifest.json')
    assert len(review['records'])==len(listing['records'])==237
    assert [(x['uid'],x['exclude'])for x in review['records']]==[(x['uid'],x['exclude'])for x in listing['records']]
    test=[z for z in listing['records'] if not z['exclude']]
    assert len(test)==complete['n']==236 and all(z['positives']>0 for z in test)
    assert len({r['parent']for r in test})==complete['parents']==59
    assert [x['exclude'] for x in review['records'] if x['exclude']]==[['thumbnail_NCC']]
    old=read(root/'panel.json');et='field/identity.json';er='field/ready.json'
    plan=record('E','remaining CiF review plan',e,original=a)
    record('E','test request','field/access.json',plan=e)
    got=record('E','test files received','field/received.json',plan=e)
    assert len(got['files'])==56
    late=record('E','identity check',et,plan=e)['rows']
    ready=record('E','review cache ready',er,identity=et,plan=e)
    record('E','scoring started','field/start_scores.json',ready=er)
    record('E','scoring complete','field/complete.json',ready=er,plan=e,start='field/start_scores.json')
    assert len(late)==ready['n']==1378
    assert Counter(tuple(r['exclude'])for r in late)=={():1324,('id',):48,('pixels','NCC'):6}
    assert ready['keep']==[i for i,x in enumerate(late) if not x['exclude']]
    remaining=[late[i]for i in ready['keep']]
    tr=read(root/'cif_train_meta.json')
    assert len(tr)==380
    assert all('train_full-' in z['path']for z in old['connectivity_only'])
    assert len(old['train_full'])==8 and len(old['test_full'])==20
    train={x['uid']for x in tr}
    images={x['pixel_sha256']for x in tr}
    assert {x['uid']for x in late if 'id'in x['exclude']}=={x['uid']for x in late if x['uid']in train}
    assert all(x['pixel_sha256']not in images for x in late if 'id'in x['exclude'])
    assert sum(x['pixel_sha256']in images for x in late if 'pixels'in x['exclude'])==5
    search=images|{x['pixel_sha256']for x in screen}
    for x in late:
        assert ('pixels'in x['exclude'])==(x['pixel_sha256']in search)
        search.add(x['pixel_sha256'])
    for k in ('uid','pixel_sha256','file_sha256'):
        seen=set()
        for group in [tr,screen,remaining]:
            keys={x[k]for x in group}
            assert len(keys)==len(group) and not seen&keys
            seen.update(keys)
    files=old['test_full']+plan['design']['order']
    assert len({z['path']for z in files})==76 and [z['rank']for z in files]==list(range(1,77))
    outrows=[]
    for series,part,data,used in [('C',old['test_full'],screen,screen),('E',plan['design']['order'],late,remaining)]:
        assert {x['shard'] for x in data}=={Path(f['path']).stem for f in part}
        nt=len({x['shard'] for x in used})
        assert nt==(20 if series=='C'else 55)
        for key in ['site','structure']:
            field=key+'_group'
            known={x[field] for x in tr if x[field]}
            keys={x[field]for x in used if x[field]}
            identified=[x for x in used if x[field]]
            assert all(x[key+'_overlap']==(x[field]in known)for x in used)
            common=sum(x[field]in known for x in identified)
            outrows.append(dict(series=series,variable=key,files=len(part),nonempty=nt,received=len(data),
              id_flags=sum('id'in x['exclude']for x in data),pixel_flags=sum('pixels'in x['exclude']for x in data),
              retained=len(used),identified=len(identified),groups=len(keys),common_groups=len(keys&known),
              images_with_training_key=common,images_with_other_known_key=len(identified)-common,
              missing=len(used)-len(identified)))
    assert [z['images_with_training_key'] for z in outrows]==[168,176,581,450]
    write(out/'test_order.csv',events)
    write(out/'cif_identity.csv',outrows)
    print('Verified',len(events),'internal events, 195 first-panel result digests, distinct input files and image screens.')
if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
