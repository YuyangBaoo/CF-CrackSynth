"""Exploratory two-factor decomposition on the first, historical Bernoulli draw.

Vary access to the query group on the point path only. The decoder is
either full or routed into eight contexts. No refitting or new data.
"""
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
import argparse
import time

import numpy as np
import torch
from point_checks import checks, decoder_maps, inventory, prediction, sam_train
from point_checks import route_maps as rm
from point_checks.context_bank import planes
from point_checks.files import Maps, seq, read, array_digest
from point_checks.network import distances, look, pool, signs
from coherent import load, stored
from estimates import OLD

ROOT = Path("../data")


def bucket(model, decoder, feat, first, loc, y, g):
    # SAM receives only true prompts. Batch equal lengths together (no padding).
    bins = defaultdict(list)
    for i, (l, t, u) in enumerate(zip(loc, y, g, strict=True)):
        r = u.ravel()[l.cell].astype("int64")
        assert np.all((r >= 0) & (r < 128))
        for a in range(8):
            take = (r % 8) != a
            assert take.any()
            bins[int(take.sum())].append((i, a, l.cell[take], t[take]))
    output = first.new_zeros((len(loc), 8, 256, 256))
    for n, items in bins.items():  # noqa: PERF102  preserve archived inference kernel
        for b in range(0, len(items), 24):
            ix, mask, c, lab = zip(*items[b : b + 24])
            tensor = lambda x: torch.as_tensor(np.asarray(x), device=first.device)
            a = tensor(ix)
            q = tensor(mask)
            prompts = sam_train.inputs(model, first[a], tensor(c), tensor(lab))
            out = sam_train.decode(decoder, [v.index_select(0, a) for v in feat], prompts)
            output[a, q] = out
    return output


def vary(net, f, raw, packed, g):
    # Keep the query flags, key flags and all replies fixed except for the point path gate.
    routed = raw.shape[1] == 8
    gr = torch.as_tensor(np.asarray(g, dtype="int64"), device=f.device).flatten(1) % 128
    n, K = packed.cell.shape
    gid = gr.gather(1, packed.cell.clamp_min(0))
    result = {nm: f.new_zeros(n, 65536) for nm in net}
    keys = look(f, packed.cell)
    values = signs(packed.y)
    for b in range(raw.shape[1]):
        a = planes(raw[:, b])
        selected = (gid % 8 == b) & packed.valid if routed else torch.zeros_like(packed.valid)
        new = torch.cat((keys, look(a, packed.cell), selected[:, :, None]), dim=-1)
        member = gr % 8 == b if routed else torch.ones_like(gr,dtype=torch.bool)
        count = int(member.sum(1).max())
        pos = member.float().topk(count, dim=1).indices
        for sl in rm.seq(count, max(256, 800000 // (n * K))):
            q = pos[:, sl]
            row = torch.cat((look(f, q), look(a, q), torch.ones_like(q[..., None])), dim=-1)
            other = gid[:, None, :] != gr.gather(1, q)[:, :, None]
            dv = distances(q, packed.cell)
            for key, model in net.items():
                w = model.weights(row, new, dv, packed.valid)
                if key == "omit_group":
                    w = w * other[..., None]
                score = model.final(row, pool(w, values))
                result[key].scatter_add_(1, q, score * member.gather(1, q))
    items = {nm: u.view(n, 256, 256) for nm, u in result.items()}
    return items


@torch.inference_mode()
def apply(model,rgb,z,loc,y,g):
    enc, net = model
    feat = rm.embed(enc,rgb)
    f = prediction.prepare_features(rgb,z,"cuda")
    c = prediction.pack(loc,y,"cuda")
    means = z.astype("f4").mean(1)
    prior = torch.as_tensor(means,device="cuda")
    out = {}
    for s,(dec,head) in net.items():
        direct = decoder_maps.Decoders.apply(
            SimpleNamespace(model=enc),dec,means,[r.cell for r in loc],y)
        full = torch.as_tensor(direct,device="cuda")[:,None]
        eight = bucket(enc.model,dec,feat,prior,loc,y,g)
        for name,context in (("full",full),("routed",eight)):
            a = vary({"omit_group":head, "use_group":head}, f, context, c, g)
            for mode,value in a.items():
                out[f"{name}_{mode}_{s}"] = stored(value)
    return out


def main(args):
    model = load(ROOT,range(3))
    t0 = time.time()
    done = 0
    for k in args.panels:
        p = ROOT / "surveys" / k
        rows,x = inventory.load(p)
        z = np.load(p/"prior.npy",mmap_mode="r")
        loc,y = checks.get(p,"both-128-0",rows)
        quota = ROOT / "quota" / k
        g = np.load(quota/"count-128-0.npy",mmap_mode="r")
        assert array_digest(g)==checks.index(quota,"sites")["count-128-0"]["layout"]
        for b in seq(len(rows),32):
            if b.start//32 % args.shards != args.shard:
                continue
            code = k + "/b%04d" % b.start
            dst = Path("factor") / (code+".npz")
            if dst.exists():
                continue
            old = Maps(Path("../scratch/independent") / code)
            old.seals = read(Path("../out/independent") / (code+".json"))["seals"]
            blocks = []
            for i in range(b.start,b.stop,4):
                q = slice(i,min(i+4,b.stop))
                blocks.append(apply(model,np.array(x[q]),np.array(z[q]),loc[q],y[q],g[q]))
            values = {m:np.concatenate([a[m] for a in blocks]) for m in blocks[0]}
            with np.load(Path("paired") / (code+".npz")) as cur:
                for s in range(3):
                    np.testing.assert_array_equal(values.pop(f"routed_omit_group_{s}"),old.fetch(f"return_{s}"))
                    # Query chunk lengths differ. Permit a one-bin discrepancy and check all threshold crossings.
                    u = values.pop(f"full_use_group_{s}")
                    v = cur[f"map{s}"]
                    assert np.max(np.abs(u.astype("i4")-v))<=1
                    if (u!=v).any():
                        print("roundoff",code,s,int((u!=v).sum()),int(((u>=0)!=(v>=0)).sum()))
            dst.parent.mkdir(exist_ok=True,parents=True)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,**values)
            tmp.replace(dst)
            done += b.stop-b.start
            print(code,done,round(time.time()-t0,1),flush=True)
            if args.stop and done>=args.stop:
                return


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--panels",nargs="+",default=OLD)
    p.add_argument("--shards",type=int,default=1)
    p.add_argument("--shard",type=int,default=0)
    p.add_argument("--stop",type=int,default=0)
    main(p.parse_args())
