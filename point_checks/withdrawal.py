"""Post-score diagnostic. Apply single-reply withdrawal to two trained controls.

The images, weights, signed points and actual full maps stay fixed. At checked
sites recompute the point-guided U-Net or the directly prompted SAM 2 decoder
after removing one reply and its location. This implements the same audit
for these two maps. No complete reference labels enter the computation.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import checks, convolution, detectors, fit, prediction, sam_train
from .audit import coefficient, held_area, moments, probability, quantize
from .design import PRIMARY, SEEDS
from .evaluation import FIRST, jobpath, map_block
from .files import file_sha, read, save, seq
from .inference import CHUNK, Study, partkey
from .observations import Paths
from .proposal import areas

METHODS = {"dec_direct": "decoder", "profile_unet": "main"}


def single(hidden, base, code, loc, y, one):
    """Estimate only the totals. Never use a zero interaction approximation."""
    res = {}
    idx = loc.cell
    count = probability(code) * hidden
    for kind in ("miss", "gain"):
        plugin = np.sum(coefficient(code, base, kind) * count)
        c = coefficient(one, base.ravel()[idx], kind)
        residual = c * (y.astype(np.float64) - probability(one))
        res[kind + "_estimate"] = float(plugin + moments(loc.pi, residual)[0])
        res[kind + "_plugin"] = float(plugin)
        res[kind + "_direct"] = float(moments(loc.pi, c * y)[0])
    return res


def hints(loc, ans):
    """Two closest replies per sign suffice to rebuild every distance field.

    Repeated cells stay distinct. A tie in the first two distances gives the
    same field after deleting either reply. Replicate scipy's rounding in hints.
    """
    c = torch.as_tensor(loc.cell, device="cuda").long()
    y = torch.as_tensor(ans, device="cuda").long()
    grid = torch.arange(65536, device="cuda")[:, None]
    d = (grid % 256 - c % 256).square() + (grid // 256 - c // 256).square()
    fields = []
    which = []
    for t in (1, 0):
        val, who = (
            d.masked_fill(y != t, 10000000)
            .to(torch.int32)
            .topk(2, dim=1, largest=False, sorted=True)
        )
        fields.append(
            torch.clamp(torch.round(torch.sqrt(val.float()) * 4), max=255).T.reshape(
                2, 256, 256
            )
        )
        which.append(who[:, 0].reshape(256, 256))
    return torch.stack(fields, 1), torch.stack(which, 0)


def remove(cells, index):
    """Gather all replies except the omitted index, retaining the original order."""
    a = torch.arange(cells.numel() - 1, device=cells.device)
    return cells[a + (a >= index[:, None]).long()]


class BlackBox:
    def __init__(self, args):
        self.args = args
        self.sam = None
        self.models = {}
        if "dec_direct" in args.methods:
            self.sam = detectors.sam(args.checkpoint)
            self.models["dec_direct"] = {
                s: sam_train.load_state(self.sam.model.sam_mask_decoder, args.direct, s)
                for s in args.seeds
            }
        if "profile_unet" in args.methods:
            self.models["profile_unet"] = {
                s: convolution.restore(args.fitted, s, key="profile_unet") for s in args.seeds
            }

    def batch(self, method, model, v, h, first, features, fi, idx):
        if method == "profile_unet":
            fields, who = h
            dist = torch.where(who == idx[:, None, None, None], fields[1], fields[0]) * 0.25
            return model(features[fi : fi + 1].expand(len(idx), -1, -1, -1), dist)
        cells, values = v
        prompts = sam_train.inputs(
            self.sam.model,
            first[fi : fi + 1].expand(len(idx), -1, -1),
            remove(cells, idx),
            remove(values, idx),
        )
        a = self.sam._features
        feats = [
            x[fi : fi + 1].expand(len(idx), -1, -1, -1)
            for x in (a["image_embed"], *a["high_res_feats"])
        ]
        # Both model and original raster are 256 square. No hole filling is used.
        return sam_train.decode(model, feats, prompts)

    def predict(self, rgb, z, loc, ans, firstblock):
        if self.sam is not None:
            self.sam.set_image_batch([np.ascontiguousarray(im) for im in rgb])
        features = prediction.prepare_features(rgb, z, "cuda")
        mean = z.astype("float32").mean(1)
        first = torch.as_tensor(mean, device="cuda")
        jobs = {(name, s): [] for name in self.models for s in self.args.seeds}
        for fi, (site, reply) in enumerate(zip(loc, ans, strict=True)):
            m = len(site.cell)
            assert m >= 2
            c = torch.as_tensor(site.cell, device="cuda").long()
            t = torch.as_tensor(reply, device="cuda").long()
            h = hints(site, reply) if "profile_unet" in self.models else None
            trial = firstblock and fi == 0
            indices = torch.arange(m, device="cuda")
            for (name, s), readouts in jobs.items():
                net = self.models[name][s]
                items = []
                for idx in indices.split(self.args.batch):
                    scores = self.batch(name, net, (c, t), h, first, features, fi, idx)
                    items.append(scores.flatten(1).gather(1, c[idx, None])[:, 0])
                one = torch.cat(items).cpu().numpy()
                if trial:
                    # Cross-check a complete removal through the single-image API.
                    which = m // 2
                    mount = np.arange(m) != which
                    target = site.cell[mount]
                    lab = reply[mount]
                    if name == "dec_direct":
                        self.sam.model.sam_mask_decoder = net
                        p = np.stack((target % 256, target // 256), 1).astype("float32")
                        ready = self.sam._prep_prompts(
                            p, lab.astype("int32"), None, mean[fi, None], True, img_idx=fi
                        )
                        mm, _, _ = self.sam._predict(
                            ready[1], ready[2], ready[3], ready[0], False, True, img_idx=fi
                        )
                        ref = mm[0, 0].cpu().numpy()
                    else:
                        inp = convolution.hints(target, lab)
                        dist = torch.as_tensor(inp[None], device="cuda").float() / 4.0
                        a, b = h
                        np.testing.assert_array_equal(
                            torch.where(b == which, a[1], a[0]).cpu().numpy(), inp
                        )
                        ref = net(features[fi : fi + 1], dist)[0].cpu().numpy()
                    got = one[which]
                    correct = ref.ravel()[site.cell[which]]
                    print(
                        "Single check",
                        name,
                        s,
                        round(float(got), 5),
                        round(float(correct), 5),
                        flush=True,
                    )
                    np.testing.assert_allclose(got, correct, atol=0.01, rtol=0.001)
                readouts.append(quantize(one))
        return jobs


@torch.inference_mode()
def run(args, panel, nets, paths):
    study = Study(panel, args)
    z = study.prior("prior")
    loc, ans = checks.get(study.root, FIRST, study.rows)
    output = args.results / panel
    n = len(ans)
    start = time.monotonic()
    keys = {}
    for name in args.methods:
        for s in args.seeds:
            log, where = jobpath(paths, panel, (FIRST, s, METHODS[name], ()))
            info = read(log / "complete.json")
            assert info["n"] == n and info["task"]["index"] == file_sha(
                study.root / "index.json"
            )
            assert info["task"]["replies"] == checks.index(study.root, "answers")[FIRST]["sha"]
            assert info["task"]["sites"] == checks.index(study.root, "sites")[FIRST]["sha"]
            p = (
                args.direct / f"sam_decoder_{s}.pt"
                if name == "dec_direct"
                else args.fitted / f"profile_unet_{s}.pt"
            )
            sha = file_sha(p)
            if name == "dec_direct":
                assert sha == info["task"]["models"]["direct"]
            keys[name, s] = (log, where, info, sha)
    done = 0
    views = 0
    for bi, block in enumerate(seq(n, CHUNK)):
        if bi % args.shard[1] != args.shard[0]:
            continue
        slug = partkey(block.start)
        leaf = output / (slug + ".json")
        if leaf.exists() and not args.pilot:
            continue
        sl = slice(block.start, min(block.start + 4, block.stop)) if args.pilot else block
        lists = {k: [] for k in keys}
        for sub in range(sl.start, sl.stop, 4):
            u = slice(sub, min(sl.stop, sub + 4))
            result = nets.predict(
                np.array(study.rgb[u]), np.array(z[u]), loc[u], ans[u], done == 0
            )
            for key, items in result.items():
                lists[key].extend(items)
            done += u.stop - u.start
        base = quantize(z[sl].astype(np.float32).mean(1))
        area = [held_area(areas(v.shape), v.cell) for v in loc[sl]]
        checks_n = sum(len(v.cell) for v in loc[sl])
        views += checks_n
        record = {}
        for (name, s), (log, where, info, sha) in keys.items():
            stock, _ = map_block(log, where, slug, info["blocks"][slug])
            scores = stock.fetch(name)[: len(area)]
            one = lists[name, s]
            out = [
                single(*items)
                for items in zip(area, base, scores, loc[sl], ans[sl], one, strict=True)
            ]
            record[name + str(s)] = dict(data=out, state=sha, block=info["blocks"][slug])
        if not args.pilot:
            save(
                leaf,
                dict(
                    start=sl.start,
                    stop=sl.stop,
                    checks=checks_n,
                    batch=args.batch,
                    results=record,
                ),
            )
        print(panel, sl.stop, n, done, views, round(time.monotonic() - start, 1), flush=True)
        if args.pilot:
            break


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("run", "maps", "checkpoint", "fitted", "direct", "results"):
        p.add_argument(k, type=Path)
    p.add_argument("--panels", nargs="+", choices=PRIMARY, default=PRIMARY)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--shard", nargs=2, type=int, default=[0, 1])
    p.add_argument("--pilot", action="store_true")
    a = p.parse_args()
    a.surveys = a.run / "surveys"
    paths = Paths(a.run, a.maps)
    paths.seal()
    fit.setup(0)
    models = BlackBox(a)
    for k in a.panels:
        run(a, k, models, paths)


if __name__ == "__main__":
    main()
