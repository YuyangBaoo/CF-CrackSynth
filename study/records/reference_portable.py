"""Allow replay of the public U-MiT diagnostic from independently obtained CSF files.
No overwriting. This wrapper reads the five historical tests from portable data,
the original validation/test files from the user's CSF tree, and weights with
weights_only=True. It cannot synthesize a new crack or reproduce a generator.
"""
from pathlib import Path
import hashlib,csv,sys,collections
sys.path.insert(0,str(Path(__file__).resolve().parent/'core'))
import reference_umit as um
import material as m,anchors
from portable import safe
class Extra:
    def __init__(self,historical,raw,catalog):
        names=collections.defaultdict(list)
        for f in raw.rglob('*'):
            if f.is_file():names[f.name.lower()].append(f)
        self.fallback=historical
        self.names=names;self.map={}
        with catalog.open(encoding='utf-8-sig') as fp:self.rows=list(csv.DictReader(fp))
        assert len(self.rows)==10000
        for r in self.rows:
            for k in ('image','label'):
                a=m.P+r[k]
                assert a not in self.map
                self.map[a]=r[k+'_file_sha']
    def read(self,k):
        if k not in self.map:return self.fallback.read(k)
        for f in self.names[safe(k).name.lower()]:
            b=f.read_bytes()
            if hashlib.sha256(b).hexdigest()==self.map[k]:return b
        raise FileNotFoundError('CSF checksum or name mismatch '+k)
def main(history,raw,catalog,weights,out,mode):
    anchors.setup(0);net=um.read_model(weights)
    out.mkdir(exist_ok=True,parents=True)
    parts,z=m.open_archive(history)
    with parts,z:
        ext=Extra(z,raw,catalog)
        if mode=='calibrate':um.calibration(ext,net,out,ext.rows)
        elif mode=='score':um.assess(ext,net,out,ext.rows)
        else:raise ValueError('choose calibrate or score')
if __name__=='__main__':main(*map(Path,sys.argv[1:6]),sys.argv[6])
