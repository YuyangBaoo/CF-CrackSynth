"""Cross the source training stream with the weights selecting adaptation examples.
Historical only, after earlier analyses. All identities in adaptation come from
the grouped real splits. Neither a public-model reproduction nor a new holdout.
"""
import hashlib,json,sys,datetime,itertools,math,os
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'core'))
def sha(f):
    h=hashlib.sha256()
    with open(f,'rb') as a:
        for block in iter(lambda:a.read(2**20),b''):h.update(block)
    return h.hexdigest()
def hashid(s):return hashlib.sha256(s.encode()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(f):return json.loads(Path(f).read_text(encoding='utf8'))
def dump(f,data):
    f=Path(f)
    if f.is_file():assert data==read(f)
    else:
        f.parent.mkdir(parents=True,exist_ok=True)
        h=f.with_suffix('.partial')
        h.write_text(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=1),encoding='utf8')
        os.replace(h,f)
D=['cracktree260','crack500','crackls315','cfd','s2ds_crack']
U,V='v6_unlinked','v6'
ARMS=['H','H_edge',U,V,'st']
PAIRS=[(V,'H'),(V,U),(V,'st'),(U,'H_edge'),('H_edge','H')]+[(a,'anchor') for a in ARMS]
COMBOS=['AA','MA','AM','MM']
NS=4000
def pool_ids(names):
    assert len(set(names))==len(names)==40000
    return sorted(names,key=lambda a:(hashid('9187|replaced|'+a),a))[:NS]
def order(n,seed):
    # Row order before substitution follows the original AdamW experiment.
    # Within each pair of passes half the identities switch to artificial data.
    # Complementary assignment on the next pass gives exactly 60 uses per ID.
    assert seed in (0,1,2) and n>=81
    rg=np.random.default_rng(41713+seed)
    mask=np.random.default_rng(91870+seed)
    syn=np.random.default_rng(91880+seed)
    a=np.stack([rg.permutation(n) for _ in range(120)])
    subs=[]
    for j in range(60):
        u=mask.permutation(n)<n//2
        subs.extend([u[a[2*j]],~u[a[2*j+1]]])
    take=np.stack(subs)
    z=np.concatenate([syn.permutation(NS) for _ in range(math.ceil(n*60/NS))])[:n*60]
    b=a.copy();b[take]=n+z
    assert a.shape==b.shape==(120,n)
    assert np.bincount(a.flatten(),minlength=n).tolist()==[120]*n
    ct=np.bincount(b.flatten(),minlength=n+NS)
    assert ct[:n].tolist()==[60]*n and ct[n:].min()>=1 and np.ptp(ct[n:])<=1
    assert (b[~take]==a[~take]).all()
    return a,b
def design(n,i):
    a,b=order(n,i)
    digest=lambda z:hashlib.sha256(z.astype('<i4').tobytes()).hexdigest()
    return dict(n=n,seed=i,slot_pairs=n*60,steps=120*math.ceil(n/16),samples=120*n,
                per_real=60,min_per_syn=n*60//NS,max_per_syn=math.ceil(n*60/NS),
                original=digest(a),replacement=digest(b))
def plan():
    return dict(scope='Retrospective only. A, B, C and D outcomes were known. No external scoring or new selection.',
        question='Do matched synthetic substitutions change the starting model, the value of adding links, or the screening bank?',
        code={s:sha(HERE/(s+'.py')) for s in ['mix_design','mix_run','mix_stats','link_control']},
        source='A grouped real training split, same architecture, seeds, example count, optimizer schedule and final epoch. Exchange exactly half the example slots for a cyclic sample from a common hash-defined pool of 4000 CSF-50K training pairs. No addition of iterations. Each original example remains in 60 passes. Every synthetic example appears at least once. Pool chosen as an explicit sensitivity at 4000, independent of the historical training log of 40000.',
        adaptation='AA is the original A. First letter is the trainable initialization. Second letter selects both teacher at seed 0 and ranker at seed 1. Always use only the same real data for source replay and rendering masks. Each bank shared across both student families. Same 64 pairs, fusion 1 and training procedure as A. No selection from the results. Ineligible banks fall back to unadapted weights as in A.',
        uncertainty='Descriptive paired signs, three seed means and ranges after omitting a target. The same images and fitted models recur. No significance decisions or changes to earlier claims.',
        measures='R1 primary. P1, AP, recall at 0.5 and 2 percent FPR, source-calibrated FPR, Dice, clDice, boundary F1. All training/validation roles as in A.',
        pilot='First source to second target only. Seed 0 trainable. Recover the original source hash, five adaptations and all original score records exactly. Verify replacement training, calibration and prediction under the original A bank with the same seed. No minimum improvement.',
        factors=COMBOS,arms=ARMS,pairs=[list(p) for p in PAIRS],sources=D,n=NS)
def validate(out):
    z=read(out/'plan.json')
    assert z['plan']==plan() and len(set(z['ids']))==len(z['ids'])==NS
    return sha(out/'plan.json'),z
if __name__=='__main__':
    for n,s in itertools.product([81,127,182,558,1860],range(3)):
        x=design(n,s)
        assert x['samples']==x['slot_pairs']*2
    print('15 replacement streams verified')
