"""Separate positive labels from the same CiF crop error audit.
Bit 1 marks class 2, including overlaps. The other stratum excludes that bit."""
import csv,sys
from pathlib import Path
import numpy as np
from screen_union import load,sha
def run(root,output):
    a=load(root/'screen_votes.json')
    c=load(root/'screen_classes.json')
    assert c['votes']==sha(root/'screen_votes.json')
    strata={v['uid']:v['class2']for v in c['windows']}
    h={v['uid']:v['counts']for v in a['records']}
    parts={v['uid']:v['shard']for v in load(root/'panelcache/identity.json')['rows'] if not v['exclude']}
    assert len(parts)==len(strata)==len(c['windows'])==480 and set(parts)==set(h)==set(strata)
    order=sorted(parts)
    all_y=np.array([h[k][32:]for k in order],dtype=np.int64)
    class2=np.array([strata[k] for k in order],dtype=np.int64)
    assert np.all((class2>=0)&(class2<=all_y)) and class2.shape==(480,32)
    votes=np.array([k.bit_count()for k in range(32)],dtype=np.int64)
    shards=sorted(set(parts.values()))
    assert len(shards)==20
    groups=np.stack([[int(parts[k]==shard)for k in order] for shard in shards])
    mult=np.random.default_rng(9187).multinomial(20,[1/20]*20,size=2000)
    weights=np.vstack([np.ones(20),mult])@groups
    rows=[]
    for target,hist in [('all',all_y),('class2',class2),('remaining',all_y-class2)]:
        area=hist.sum(1)
        positive=area>0
        for rule,freq,k in [('pooled',votes,5),('joint',votes==5,1)]:
            total=area*k
            err=hist@freq
            assert np.all(err<=total)
            rate=np.divide(err,total,out=np.zeros(len(err)),where=positive)
            # Repeated teachers always remain in the same crop and file.
            row=dict(target=target,rule=rule,positive=int(positive.sum()),Y=int(area.sum()),
                     assignments=int(total.sum()),YV=int(err.sum()),total_files=int((groups@positive>0).sum()))
            for term,top,bot in [('pixel',err,total),('window',rate,positive)]:
                den=weights@bot
                ok=den>0
                assert ok[0] and ok.sum()>1
                ratio=(weights[ok]@top)/den[ok]
                lo,hi=np.percentile(ratio[1:],[2.5,97.5])
                row.update({term:float(ratio[0]),term+'_lo':float(lo),term+'_hi':float(hi),term+'_draws':int(ok.sum()-1)})
            rows.append(row)
    for i in [0,1]:
        for key in ('Y','assignments','YV'):assert rows[i][key]==rows[i+2][key]+rows[i+4][key]
    assert rows[0]['YV']==3904780 and rows[1]['YV']==656308
    with output.open('x',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    print('checked six teacher strata')
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3:raise SystemExit('python -B screen_strata.py ARCHIVE NEW_CSV')
    run(*map(Path,sys.argv[1:]))
