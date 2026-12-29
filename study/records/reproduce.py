"""Reproduce the fixed design stage by stage. No inference on an undeclared split.
The separate readouts and summary reproduction routes in README need much less work.
Permanent outputs go only below the project path provided by the researcher.
"""
from pathlib import Path
import sys,os,subprocess,argparse,json,hashlib,shutil,csv
import later_stages as later
HERE=Path(__file__).resolve().parent
CORE=HERE/'core'
D=('cracktree260','crack500','crackls315','cfd','s2ds_crack')
def get(p):return json.loads(Path(p).read_text(encoding='utf8'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify_source():
    lock=get(HERE/'record/design_lock.json')
    real={p.name:digest(p) for p in CORE.iterdir() if p.suffix in ('.py','.json')}
    if real!=lock['files']:raise ValueError('core files changed after the historical freeze')
    assert digest(HERE/'gate/gate.json')==lock['gate'] and lock['feasibility']
    assert digest(HERE/'dev/grid.csv')==lock['development']['grid_hash']
    assert get(HERE/'dev/selection.json')['cap']==64 and get(HERE/'dev/selection.json')['rho']==1
    print('Verified',len(real),'fixed source files, validation gate and selection.',flush=True)
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('step',choices=['check','unit','data','source','development','historical','score','external-input','external-fit','external-seal','external-input-test','external-score','external-tables','diagnostics','readouts','strong-fit','strong-score','factor-fit','factor-score','reference-fit','reference-score','turnover','timer','check-panel','one','tables']+later.STEPS)
    ap.add_argument('--project',type=Path,default=Path('replication'))
    ap.add_argument('--checkpoint',type=Path,help='released U-MiT checkpoint, or supplied source zip for restore')
    ap.add_argument('--raw',type=Path);ap.add_argument('--csf',action='store_true',help='include 64 CSF source replay examples when preparing data')
    ap.add_argument('--branch',choices=['A','B'],default='A')
    ap.add_argument('--workers',default=6,type=int)
    ap.add_argument('--source',choices=range(5),type=int,nargs='+')
    ap.add_argument('--target',choices=range(5),type=int,nargs='+')
    ap.add_argument('--retain-histograms',action='store_true')
    ap.add_argument('--commands',action='store_true',help='print commands only')
    a=ap.parse_args()
    if not __debug__:ap.error('Enable Python assertions.')
    verify_source()
    if a.step=='check':return
    if a.workers<1:ap.error('positive workers required')
    if (a.source or a.target) and a.step not in ['score','historical']:ap.error('subsets are supported for historical and score only')
    root=a.project.resolve()
    if root==HERE or root==CORE or CORE in root.parents:ap.error('choose a separate run directory')
    if not a.commands:root.mkdir(parents=True,exist_ok=True)
    data=root/'data';weights=root/'A';models=root/'models';dev=HERE/'dev';scores=root/'retrospective_scores'
    cif=root/'cif_rgb';train=root/'train_shards';test=root/'test_shards'
    fp6=root/'historic_id.npz';fptr=root/'train_full_id.npz';lock=root/'freeze.json'
    cache=root/'panelcache';panel=root/'panelresults';out=root/'analysis'
    env=os.environ.copy()
    env['PYTHONPATH']=os.pathsep.join(map(str,[CORE,HERE,env.get('PYTHONPATH','')]))
    env.update(PYTHONDONTWRITEBYTECODE='1',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='2')
    def call(name,*args):
        f=CORE/(name+'.py')
        if not f.exists():f=HERE/(name+'.py')
        if not f.exists():raise FileNotFoundError(f)
        cmd=[sys.executable,'-Bu',str(f),*map(str,args)]
        print(subprocess.list2cmdline(cmd),flush=True)
        if not a.commands:subprocess.run(cmd,check=True,cwd=CORE,env=env)
    if a.step in later.STEPS:return later.execute(a,root,call)
    def declare():
        f=models/'design_lock.json'
        if not f.is_file():call('seal3','retrospective','--gate',HERE/'gate/gate.json','--dev',dev,'--models',models)
        elif get(f)['files']!=get(HERE/'record/design_lock.json')['files']:raise RuntimeError('different core')
    if a.step=='tables':
        return call('rebuild_tables',root/'tables')
    if a.step=='unit':
        cmd=[sys.executable,'-B','-m','unittest','discover','-s',str(CORE),'-p','test_*.py']
        print(subprocess.list2cmdline(cmd))
        if not a.commands:subprocess.run(cmd,cwd=CORE,check=True,env=env)
        return
    if a.step=='data':
        if not a.raw:ap.error('data requires --raw with the extracted licensed source files')
        return call('portable','rebuild',HERE/'catalog',data,'--raw',a.raw.resolve(),*(['--csf'] if a.csf else []))
    if a.step=='one':
        return call('replay_one',data,weights,HERE/'models',root/('one_'+a.branch+'.json'),'--branch',a.branch)
    if a.step in ['reference-fit','reference-score']:
        if not a.raw or not a.checkpoint:ap.error('--raw and --checkpoint are required')
        call('reference_portable',data,a.raw.resolve(),HERE/'catalog/CSF-validation-test.csv',a.checkpoint.resolve(),root/'reference2',
             'calibrate' if a.step=='reference-fit' else 'score')
        if a.step=='reference-score' and all((scores/q).exists() for q in ('A','B')):
            call('extensions',root,out,'umit')
        return
    if a.step=='source':
        return call('more_anchors',data,weights,'--seeds',0,1,2,'--full')
    if a.step=='development':
        call('anchors',data,root/'TUT','--reproduce-selection')
        return call('develop',data,root/'TUT',root/'TUT_dev','--reproduce-selection')
    if a.step=='historical':
        declare()
        extra=(['--sources',*a.source] if a.source else [])+(['--targets',*[D[i] for i in a.target]] if a.target else [])
        return call('trainlab',data,models,weights,dev,'--branch',a.branch,'--full',*extra)
    if a.step=='score':
        extra=(['--source',*a.source] if a.source else [])+(['--target',*a.target] if a.target else [])
        call('scorelab',data,models,scores,root/('scratch_'+a.branch),'--branch',a.branch,'--role','test','--workers',a.workers,*extra)
        if not extra:
            call('aggregate',a.branch,scores,out)
            call('secondary_intervals',a.branch,root,out)
        return
    if a.step=='strong-fit':return call('strong_baseline','fit',data,root/'strong')
    if a.step=='strong-score':
        # Create output paths before the original script writes its first bootstrap array.
        if not a.commands:
            for s in D:
                for t in D:
                    if s!=t:(root/'strong/scores'/f'{s}_to_{t}').mkdir(parents=True,exist_ok=True)
        call('strong_baseline','score',data,root/'strong','--models',models,'--temp',root/'scratch_plus','--workers',a.workers)
        return call('extensions',root,out,'bplus')
    if a.step=='diagnostics':
        call('gradient_audit',CORE,data,models,root/'grads',a.branch)
        jobs=['banks'+a.branch,'grad'+a.branch]
        if a.branch=='A':
            call('probe_checks',data,models,cif,root/'mechanism')
            call('queue_extension',CORE,data,models,root/'dual')
            call('negative_controls',CORE,data,models,scores,root/'negative_controls')
            jobs+=['mechanism','dual','negative']
        return call('extensions',root,out,*jobs)
    if a.branch!='A':ap.error('the independent panel uses real-only anchors')
    if a.step=='factor-fit':return call('factor_controls','fit',data,root/'factors',weights)
    if a.step=='factor-score':
        call('factor_controls','score',data,root/'factors',models,root/'scratch_factor',a.workers)
        return call('factor_controls','summary',root,out)
    if a.step=='turnover':
        call('turnover','run',data,models,scores,root/'turnover')
        return call('turnover','summary',root,out)
    if a.step=='timer':return call('timing',models,root/'timing.json')
    if a.step=='check-panel':return call('audit_panel',root,root/'panelcheck.json',*(['--counts'] if a.retain_histograms else []))
    if a.step=='external-input':
        call('cif_full','fetch-train',train)
        call('cif_full','cache-train',train,'--out',cif)
        call('fingerprint_rgb','historical',data,fp6)
        return call('fingerprint_rgb','train',train,fptr,'--cache',cif)
    if a.step=='external-fit':
        declare()
        return call('trainlab',data,models,weights,dev,'--branch','A','--cif',cif,'--targets','cif','--full')
    if a.step=='external-seal':
        return call('seal3','external','--archive',data,'--models',models,'--dev',dev,'--training',cif,'--ref6',fp6,'--reftrain',fptr,'--out',lock)
    if a.step=='external-input-test':
        call('stage_test',lock,test)
        return call('external_cache',test,models,lock,cif,fp6,fptr,cache)
    if a.step=='external-score':
        return call('external_eval',cache,models,lock,panel,'--workers',a.workers,*(['--store'] if a.retain_histograms else []))
    if a.step=='external-tables':
        call('aggregate','C',panel,out,'--lock',lock)
        return call('secondary_intervals','C',root,out)
    if a.step=='readouts':return call('build_readouts',weights,models,scores,lock,root/'readouts.json')
    raise NotImplementedError(a.step)
if __name__=='__main__':main()
