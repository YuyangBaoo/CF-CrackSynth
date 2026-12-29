"""Diagnose in-memory versus recorded validation-grid key types. No rounding."""
from pathlib import Path
import json,sys
def compare(archive,base,prior,dest):
    import material as m,trainlab as tl,anchors,scorelab as sl,ruler,fastscore
    part,z=m.open_archive(archive);s,t=m.D[:2]
    result=[]
    with part,z:
        cal=sl.calibration(z,s)
        for b in ['A','B']:
            for arm in ['v6_unlinked','v6']:
                anchors.setup(0)
                old=tl.read(tl.route(prior,b,s,t)/(arm+'_0.json'))
                net=ruler.prepnet(tl.get_state(base,old['model']))
                now=sl.cal_all(net,None,[arm],cal)[arm]
                data=old['cal'];converted=json.loads(json.dumps(now,allow_nan=False))
                assert now!=data and converted==data
                assert dict(now,curve={str(k):v for k,v in now['curve'].items()})==data
                result.append(dict(branch=b,arm=arm,raw_key=type(next(iter(now['curve']))).__name__,
                        stored_key=type(next(iter(data['curve']))).__name__,calibration_equal_after_keys_only=True,
                        n_keys=len(data['curve']),model=old['model']))
                print(b,arm,'exact values after changing only key types',flush=True)
    tl.dump(dest,result)
if __name__=='__main__':compare(*map(Path,sys.argv[1:]))
