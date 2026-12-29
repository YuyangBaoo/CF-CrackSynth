"""Regenerate one accepted-pair bank, H, U and V6, and, for A, P.
Requires raw reconstruction and matching source weights. Uses no validation or test
labels. Compares the new tensor digests and readout against the recorded fits.
An exact digest can depend on the GPU, software and deterministic flags.
"""
from pathlib import Path
import argparse,sys,json,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import anchors,trainlab as tl,material as m,matrix,scenes,observer as ob,intervention as it,ruler
import numpy as np,torch
def verify(dataset,fit,record,branch,source,target,seed):
    assert branch in ['A','B'] and target in m.D and source in m.D and target!=source and seed in (0,1,2)
    folder=tl.route(record,branch,source,target)
    expected=tl.read(folder/'rank.json')
    if expected.get('failure'):raise ValueError('This direction retained the anchor. No matched training bank.')
    raw,z=m.open_archive(dataset)
    with raw,z:
        ids,xy=matrix.samples(z,source,labeled=True)
        replay,_=matrix.replay_source(z,xy,branch,64)
        states=matrix.anchors_for(z,source,branch,fit)
        tid,x=matrix.samples(z,target,labeled=False)
    anchor=states[seed]
    report=dict(source=source,target=target,seed=seed,branch=branch)
    if branch=='A':
        packet=ob.make_bank(x,tid,xy[1],ids)
        assert ob.metadata(packet[0])==tl.read(folder/'probe_bank.json')
        anchors.setup(seed);net=ruler.prepnet(anchor)
        info=ob.estimate(net,packet,xy[1],ob.CONTROLS)
        head=info['heads']['probe']
        reference=tl.read(folder/'observer'/f'{seed}.json')['estimate']['heads']['probe']
        assert head['t']==reference['t'] and head['fallback']==reference['fallback']
        v=lambda r:np.array([r['center'],r['sd'],*r['w']])
        report['parameter_error']=float(np.max(np.abs(v(head)-v(reference))))
        report['head_close']=bool(np.allclose(v(head),v(reference),rtol=1e-6,atol=1e-6))
        del net,packet,info
    bank,log=scenes.bank(x,tid,xy[1],ids,states,K=64)
    report.update(bank=log['digest'],bank_exact=log['digest']==expected['digest'],
        draw_count=len(log['draws']),accepted=len(bank),identities=len({v['bgid'] for v in bank}))
    for arm in ['H','v6_unlinked','v6']:
        rec=tl.read(folder/arm/f'{seed}.json')
        assert anchors.state_hash(anchor)==rec['anchor']
        state,md=it.adapt(anchor,replay,bank,seed,arm)
        report[arm]=dict(model=md['sha256'],model_exact=rec['model']==md['sha256'],recorded=rec['model'],
             mean_loss_absolute_error=abs(md['loss']-rec['training']['loss']),steps=md['updates'])
        del state
        print(arm,'verified state',report[arm]['model_exact'],flush=True)
    report['all_matched']=bool(report['bank_exact'] and report.get('head_close',True) and all(report[a]['model_exact'] for a in ('H','v6_unlinked','v6')))
    return report
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('data','anchors','records','report'):ap.add_argument(name,type=Path)
    ap.add_argument('--source',default='cracktree260');ap.add_argument('--target',default='crack500')
    ap.add_argument('--branch',choices=['A','B'],default='A')
    ap.add_argument('--seed',type=int,choices=range(3),default=0)
    a=ap.parse_args()
    if not __debug__:ap.error('Do not disable assertions.')
    out=verify(a.data,a.anchors,a.records,a.branch,a.source,a.target,a.seed)
    with a.report.open('x',encoding='utf8') as f:json.dump(out,f,indent=1)
    if not out['all_matched']:sys.exit('Exact comparison failed. See the report for the scope of the difference.')
