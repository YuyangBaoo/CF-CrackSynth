"""Same intervention on the published U-MiT. Train only 7,121 parameters and freeze
the image encoder, earlier decoder stages, dropout and BN buffers. No normalization
specific to a downstream dataset is used. Float32 frozen activations are cached.
This pilot has development-validation reads only. No external evaluation."""

import json, sys, time, math, argparse
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import material as m, anchors, fastscore as fs, intervention as it, reference_umit as pub
import pilot, contexts as q, paired_changes as c, scenes


class Head(nn.Module):
    def __init__(self, net):
        super().__init__()
        self.last = net.decoder.blocks[-1]
        self.seg = net.segmentation_head
        assert sum(p.numel() for p in self.parameters()) == 7121

    def forward(self, x):
        return self.seg(self.last(x, 256, 256, skip_connection=None))


@torch.no_grad()
def features(net, x, head, host=False):
    n = len(x)
    result = torch.empty((n, 32, 128, 128), device="cpu" if host else "cuda", dtype=torch.float32)
    for j in range(0, n, 8):
        if isinstance(x, np.ndarray):
            a = m.image_tensor(x[j : j + 8], "cuda")
        else:
            a = x[j : j + 8].float() / 255
        st = net.encoder(a)
        shape = [q.shape[2:] for q in st][::-1]
        levels = st[1:][::-1]
        y = net.decoder.center(levels[0])
        for r, layer in enumerate(net.decoder.blocks[:-1]):
            y = layer(y, *shape[r + 1], skip_connection=levels[r + 1])
        assert tuple(y.shape) == (len(a), 32, 128, 128) and y.dtype == torch.float32
        if not j:
            direct = net(a)
            other = head(y)
            assert torch.equal(other, direct), float((other - direct).abs().max())
        result[j : j + len(a)] = y.detach().contiguous()
    return result


@torch.no_grad()
def predict(head, x):
    b = []
    for a in x.split(8):
        b.append(head(a.cuda())[:, 0].cpu().numpy())
    return np.concatenate(b)


def fit(head, start, features, truth, cores, seed, arm, lr):
    anchors.setup(seed)
    head.load_state_dict(start)
    head.eval()
    optim = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01, foreach=False)
    rng = torch.Generator(device="cuda").manual_seed(513058 + seed)
    losses = []
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    begin = time.monotonic()
    for j in range(100):
        block = features[j * 24 : (j + 1) * 24].cuda()
        optim.zero_grad(set_to_none=True)
        src = head(block[:8])
        l = anchors.seg(src, truth[8 * j : 8 * j + 8])
        aux = l.new_zeros(())
        if arm != "replay":
            a, b = cores[8 * j : 8 * j + 8].unbind(1)
            first, last = head(block[8:]).chunk(2)
            aux = c.objective(first, last, a, b, arm, rng)
        (l + 0.2 * aux).backward()
        optim.step()
        losses.append(torch.stack([l.detach(), aux.detach()]))
    loss = torch.stack(losses).cpu().numpy()
    snap = anchors.cp(head)
    assert np.isfinite(loss).all()
    assert all(
        torch.equal(v, start[k])
        for k, v in snap.items()
        if k.endswith(("running_mean", "running_var", "num_batches_tracked"))
    )
    return snap, dict(
        loss=loss.mean(0).tolist(),
        sec=time.monotonic() - begin,
        sha256=anchors.state_hash(snap),
        peak_gib=torch.cuda.max_memory_allocated() / 2**30,
    )


def training_features(net, head, xy, x, mask, seed, host=False):
    ii = it.epochs(len(xy[0]), 800, 50007 + seed)
    selected = xy[0][ii]
    src = torch.as_tensor(selected, device="cuda").permute(0, 3, 1, 2).contiguous()
    tg = torch.as_tensor(xy[1][ii, None], device="cuda", dtype=torch.float32)
    rows = torch.cat([t.reshape(100, 8, 3, 256, 256) for t in [src, x[:, 0], x[:, 1]]], 1).reshape(
        -1, 3, 256, 256
    )
    del src
    return features(net, rows, head, host), tg, mask


def run(args):
    anchors.setup(0)
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    net = pub.read_model(q.ROOT / "U-MiT_best_val.pth").eval()
    for p in net.parameters():
        p.requires_grad_(False)
    head = Head(net).eval()
    for p in head.parameters():
        p.requires_grad_(True)
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 7121
    initial = anchors.cp(head)
    val = {}
    for j, t in enumerate(q.D):
        _, (x, y) = pilot.cache(t, "val", True)
        fx = features(net, x, head, args.host)
        val[str(j)] = (fx, y)
        p = predict(head, fx)
        obs = fs.metrics(y, p)
        print(
            "start",
            t,
            round(obs["budgets"]["0.01"]["recall"] * 100, 3),
            round(obs["ap"] * 100, 3),
            flush=True,
        )
    ids, xx = q.support("tutproxy")
    for i in args.sources:
        s = q.D[int(i)]
        _, xy = pilot.cache(s, "train", True)
        for seed in map(int, args.seeds):
            b = time.monotonic()
            head.load_state_dict(initial)
            a, y = c.shocks(xx, c.basis(xy[1]), seed)
            pack = training_features(net, head, xy, a, y, seed, args.host)
            print(
                "cache",
                s,
                round(time.monotonic() - b, 2),
                round(torch.cuda.max_memory_allocated() / 2**30, 2),
                flush=True,
            )
            for lr in map(float, args.rate.split(",")):
                for arm in args.arms.split(","):
                    dst = out / f"{i}_{seed}_{lr}_{arm}.json"
                    if dst.exists():
                        continue
                    ck, train = fit(head, initial, *pack, seed, arm, lr)
                    scores = {}
                    for j, (f, gt) in val.items():
                        if i == j:
                            continue
                        logit = predict(head, f)
                        r = fs.metrics(gt, logit)
                        scores[i + j] = {
                            "r1": r["budgets"]["0.01"]["recall"],
                            "ap": r["ap"],
                            "hash": c.digest(logit),
                        }
                    rec = dict(
                        source=s,
                        arm=arm,
                        carrier=scenes.ids_digest(ids),
                        val=scores,
                        fit=train,
                        lr=lr,
                        seed=seed,
                        initial=anchors.state_hash(initial),
                        render=c.digest(a),
                        targets=c.digest(y),
                        checkpoint=pub.EXPECTED,
                    )
                    q.writeonce(dst, rec)
                    print(
                        dst.stem,
                        round(train["sec"], 1),
                        [round(100 * v["r1"], 2) for v in scores.values()],
                        flush=True,
                    )
            del pack, a, y
    print("complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sources", default="30142")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--host", action="store_true")
    ap.add_argument("--rate", default="0.00005,0.0005")
    ap.add_argument("--arms", default="union,direct,union_shuffle,replay")
    run(ap.parse_args())
