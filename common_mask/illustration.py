"""Diagnostic for the historical worked example. Compare literal deletions against the batched implementation."""
from pathlib import Path
import sys
import numpy as np
import torch
from point_checks.proposal import Locations
from point_checks import field, fit
from point_checks.audit import quantize
from coherent import pair, load


def delete(l, j):
    return Locations(l.shape,*(np.delete(a,j) for a in (l.pixel,l.cell,l.pi,l.split)))


@torch.inference_mode()
def run(image, ref):
    fit.setup(0)
    uid, shape, x, z = field.from_photo(image, Path("reference/U-MiT_best_val.pth"), "cuda")
    loc = field.draw(uid,shape,z,128,0)
    print(uid,len(loc.pixel))
    np.testing.assert_array_equal(ref["site"],loc.pixel)
    print("prior",np.max(np.abs(quantize(z.astype("f4").mean(0)).astype("i4")-ref["base"])))
    y = ref["y"]
    model = load(Path("../data"),[0])
    v = pair(model,x[None],z[None],[loc],[y])
    pos = np.flatnonzero(y)
    held = []
    for j in pos:
        q = pair(model,x[None],z[None],[delete(loc,j)],[np.delete(y,j)],omit=False)
        held.append(np.stack([q[n][0] for n in ("base0","map0")]))
    fields = np.stack(held)
    one = fields.reshape(len(pos),2,-1)[np.arange(len(pos)),:,loc.cell[pos]]
    print("literal vs batch",abs(one.astype("i4")-v["withdraw0"]).max())
    assert np.array_equal(one>=0,v["withdraw0"]>=0)
    full = np.stack([v["base0"][0],v["map0"][0]])
    print(pos,full.reshape(2,-1)[:,loc.cell[pos]].T,one)
    np.savez_compressed("example.npz",uid=uid,full=full,pos=pos,held=fields,site=loc.pixel,
                        pi=loc.pi,cell=loc.cell,y=y,shape=shape,one=one,withdraw=v["withdraw0"])


if __name__=="__main__":
    with np.load(sys.argv[2]) as ref:
        run(Path(sys.argv[1]),ref)
