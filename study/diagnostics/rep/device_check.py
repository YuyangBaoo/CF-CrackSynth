"""Check CPU sensitivity on the four photographed cases at the fixed source threshold.
This is a device diagnostic on illustrations, not a new performance test.
"""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np
from example_models import HERE, ARMS, read, sha, checked_models, predict, photograph
from case_checks import restore

def evaluate(records, models, test, checked, output):
    if output.exists():
        raise FileExistsError('Choose a new CSV path')
    sys.path[:0] = [str(records/'core'),str(records)]
    weights = checked_models(models,records)
    result = []
    for case in read(HERE/'data/cases.json'):
        j=case['zero_index']
        tiles=photograph(records,test,j)
        with np.load(checked/('%03d.npz'%j),allow_pickle=False)as z:
            ref, binary = z['ref'], z['p']
        pos=(ref<8)&((ref&7)>0)
        neg=(ref==0)
        for a,(arm,params) in enumerate(weights.items()):
            model_name='cracktree260_0_'+ARMS[arm]+'_%03d.npz'%j
            with np.load(HERE/'tiles'/model_name,allow_pickle=False)as z:
                original=z['scoretiles']
            pred=predict(tiles,params,'cpu')
            threshold=case['t']
            base=restore(ref.shape,original)>=threshold
            new=restore(ref.shape,pred)>=threshold
            assert np.array_equal(base,binary[a])
            d=abs(pred-original)
            row=dict(uid=case['uid'],arm=arm,threshold=threshold,reference_score_sha256=sha(original.tobytes()),
                     cpu_score_sha256=sha(pred.tobytes()),cpu_max_abs=d.max(),cpu_mean_abs=d.mean(),
                     positions=base.size,mask_disagreements=int((new!=base).sum()))
            for label,mask in [('reference',base),('cpu',new)]:
                tp,fp=int((mask&pos).sum()),int((mask&neg).sum())
                dice=2*tp/(int(pos.sum())+tp+fp)
                for field,value in [('tp',tp),('fp',fp),('dice',dice)]:
                    if label=='reference':
                        assert abs(value-case[field][a])<1.e-10,(case['uid'],field,value,case[field][a])
                    row[label+'_'+field]=value
            print(row['uid'],arm,row['mask_disagreements'],'changed bits. Dice difference',row['cpu_dice']-row['reference_dice'],flush=True)
            result.append(row)
    with output.open('x',encoding='utf8',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
    print(len(result),'records.',sum(r['mask_disagreements']for r in result),'changes.')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Use default Python assertions')
    ap=argparse.ArgumentParser(description=__doc__)
    for path in ['records','models','test','checked','output']:ap.add_argument(path,type=Path)
    evaluate(**vars(ap.parse_args()))
