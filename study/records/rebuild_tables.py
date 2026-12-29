"""Re-aggregate the archived run records without raw images, torch, or network access.
There are deliberately two checks. SHA-256 verifies delivered files. Recalculation
then compares names, keys, coefficients and all numeric cells in the analysis tree.
"""
import sys,os,json,csv,itertools,hashlib,math,subprocess,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
os.environ.update(MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as s:
        for a in iter(lambda:s.read(1<<20),b''):h.update(a)
    return h.hexdigest()
def integrity(root):
    catalog=root/'SHA256SUMS'
    if not catalog.exists():raise FileNotFoundError('Run this in the expanded replication package.')
    n=0;verified=set()
    for line in catalog.read_text(encoding='ascii').splitlines():
        q,k=line.split('  ',1);target=(root/k).resolve()
        assert target.is_relative_to(root) and k not in verified,k
        assert target.is_file() and digest(target)==q,k
        verified.add(k);n+=1
    must={'reproduce.py','rebuild_tables.py','core/protocol3.json','record/design_lock.json','freeze.json',
           'analysis/A/model.csv','analysis/B/model.csv','analysis/C/decision.json','readouts.json','README.md',
           'deep/freeze.json','analysis/D/planned.csv','analysis/footprint/batch_comparisons.csv','analysis/localization/influence.csv',
           'analysis/teacher_ranges.csv','analysis/teacher_union.csv','analysis/teacher_classes.csv','screen_votes.json','screen_classes.json','analysis/overlap/gap.csv','field/plan.json','field/received.json',
           'verify_correspondence.py','regret_certificate.py','record/pairing_exact.json','record/regret_exact.json'}
    assert must<=verified,must-verified
    print('Verified checksums for',n,'files.',flush=True)
def equal(a,b):
    if a==b:return True
    if isinstance(a,(dict,list)) or isinstance(b,(dict,list)):
        if isinstance(a,dict) and isinstance(b,dict) and set(a)==set(b):return all(equal(v,b[k]) for k,v in a.items())
        if isinstance(a,list) and isinstance(b,list) and len(a)==len(b):return all(equal(x,y) for x,y in zip(a,b))
        return False
    if a is None or b is None:return False
    if isinstance(a,str) and isinstance(b,str) and a.isdigit() and b.isdigit():return False
    try:return math.isclose(float(a),float(b),abs_tol=1.e-11,rel_tol=5.e-13)
    except (ValueError,TypeError):return False
def match(a,b):
    assert a.is_file() and b.is_file(),(a,b)
    if a.suffix=='.json':
        assert equal(json.loads(a.read_text(encoding='utf8')),json.loads(b.read_text(encoding='utf8'))),a
        return 1
    if a.suffix!='.csv':raise TypeError(a)
    with a.open(encoding='utf-8-sig',newline='') as l, b.open(encoding='utf-8-sig',newline='') as r:
        f,g=csv.DictReader(l),csv.DictReader(r)
        assert set(f.fieldnames)==set(g.fieldnames),(a,b)
        n=0
        for j,(x,y) in enumerate(itertools.zip_longest(f,g),2):
            assert x is not None and y is not None,(a,j)
            if x!=y:
                for k,v in x.items():
                    if not equal(v,y[k]):raise AssertionError((a.name,j,k,v,y[k]))
            n+=len(x)
        return n
def main(dest,only):
    integrity(HERE)
    if only=='integrity':return
    def call(path,*args):
        print('Running',path,*[str(x) for x in args if not isinstance(x,Path)],flush=True)
        subprocess.run([sys.executable,'-Bu',str(HERE/path),*map(str,args)],cwd=HERE,check=True)
    dest=dest.resolve()
    if dest.exists():raise FileExistsError('Choose a new output directory. Existing results are never overwritten.')
    dest.mkdir(parents=True)
    src=HERE/'analysis';target=dest/'analysis'
    call('reproduce.py','check')
    if only in ('all','checks','mathematics'):
        checks=[('verify_correspondence','pairing_exact'),('regret_certificate','regret_exact')]
        if only!='mathematics' and (src/'E').is_dir():checks.append(('check_lists','check_lists'))
        out={}
        for entry,proof in checks:
            filename=proof+'.json';result=dest/filename
            call(entry+'.py',*([src/'E'] if entry=='check_lists' else []),result)
            out[proof]=match(HERE/'record'/filename,result)
        (dest/'checks.json').write_text(json.dumps(out,indent=1),encoding='utf8')
        print('Reproduced',len(out),'separate verification records.',flush=True)
        if only=='mathematics':return
    if only in ('all','historic','primary'):
        for b in ('A','B'):
            call('aggregate.py',b,HERE/'retrospective_scores',target)
            if only!='primary':call('secondary_intervals.py',b,HERE,target)
    if only in ('all','panel','primary'):
        call('aggregate.py','C',HERE/'panelresults',target,'--lock',HERE/'freeze.json')
        call('audit_panel.py',HERE,dest/'panel_arithmetic.json')
        if only!='primary':
            call('secondary_intervals.py','C',HERE,target)
            call('panel_breakdown.py',HERE,target/'localization')
    if only in ('all','historic'):
        call('extensions.py',HERE,target)
        call('turnover.py','summary',HERE,target)
        call('factor_controls.py','summary',HERE,target)
        call('moment_check.py',HERE,target/'projection_check.csv')
        call('mask_overlap.py','summary',HERE/'overlap',target/'overlap')
        call('csf_rgb.py','summary',HERE/'overlap',target/'overlap')
        call('csf_strata.py','summary',HERE/'overlap',HERE/'reference2',target/'overlap')
        call('csf_standard.py',HERE/'overlap',target/'overlap')
    if only=='all':
        call('teacher_ranges.py',HERE,target)
        call('screen_union.py','tables',HERE,target/'teacher_union.csv')
        call('screen_strata.py',HERE,target/'teacher_classes.csv')
    if only in ('all','later'):
        call('deep_lock.py','check',HERE/'deep/freeze.json')
        call('deep_stats.py',HERE/'deep',target/'D')
        call('review_tables.py',HERE,target/'review')
        call('review_comparators.py',HERE,target/'review')
        call('coverage_evidence.py',HERE,target/'footprint')
        call('profile_sampler.py','summary',HERE/'deep',target/'footprint')
    if only in ('all','checks'):
        for name,where in [('role_stats','roles'),('exact_stats','exact'),('common_grid','exact'),('field_stats','E'),('allocation_check','allocation'),('link_stats','links'),('edit_stats','edit'),('mix_stats','mix'),('public_stats','xfer'),('identity_audit','identity'),('cost_tables','cost')]:
            if (src/where).is_dir():call(name+'.py',HERE,target/where)
    if only in ('all','archive'):
        call('core/summarize_truth.py',HERE/'evidence/audit',target/'previous_teachers')
        call('rdd_ledger.py','verify',HERE/'recovered/rdd_restore',HERE/'recovered/rdd_evidence',target/'roads')
    maps=sorted(x.relative_to(target) for x in target.rglob('*') if x.is_file())
    if only=='all':
        full=sorted(x.relative_to(src) for x in src.rglob('*') if x.is_file())
        assert maps==full,(set(maps)-set(full),set(full)-set(maps))
    checked={k.as_posix():match(src/k,target/k) for k in maps}
    assert checked
    print('Compared',len(checked),'files and',sum(checked.values()),'CSV fields and JSON documents.',flush=True)
    (dest/'verified.json').write_text(json.dumps(checked,indent=1),encoding='utf8')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',nargs='?',type=Path,default=Path('recomputed'))
    p.add_argument('--only',choices=('integrity','mathematics','primary','historic','archive','panel','later','checks','all'),default='all')
    a=p.parse_args()
    if not __debug__:p.error('Keep assertions enabled.')
    main(a.out,a.only)
