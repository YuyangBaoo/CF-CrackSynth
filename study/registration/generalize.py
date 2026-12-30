"""Create models using a common carrier set for transport to new domains.
The only optional diagnostic reads the grouped development validation splits.
No code to download/examine prospective test images or annotations.
"""

import time, sys, json, os, argparse
from pathlib import Path
import torch, numpy as np
import anchors, scenes
import contexts as q
from pilot import cache, metrics, predict
import paired_changes as c


def store_state(state, wt):
    if wt.exists():
        check = torch.load(wt, map_location="cpu", weights_only=True)
        assert anchors.state_hash(state) == anchors.state_hash(check)
        return
    wt.parent.mkdir(parents=True, exist_ok=True)
    tmp = wt.with_suffix(".part")
    with tmp.open("xb") as f:
        torch.save(state, f)
    assert anchors.state_hash(state) == anchors.state_hash(
        torch.load(tmp, map_location="cpu", weights_only=True)
    )
    tmp.rename(wt)


def load_state(meta, weights):
    state = torch.load(
        Path(weights) / (meta["state"] + ".pt"), weights_only=True, map_location="cpu"
    )
    assert anchors.state_hash(state) == meta["state"]
    return state


def run(args):
    view = q.selected(args.lock)
    dst = Path(args.out)
    dst.mkdir(exist_ok=True, parents=True)
    mode = args.set
    if mode in ("cif336", "tutproxy"):
        bg, carriers = q.support(mode)
    else:
        with np.load(args.set, allow_pickle=False) as d:
            bg, carriers = c.choose(d["id"].tolist(), d["x"])
            mode = Path(args.set).stem
    assert carriers.shape == (64, 256, 256, 3)
    meta = dict(
        tag=mode,
        view=view,
        uid=bg,
        ids=scenes.ids_digest(bg),
        rgb=c.digest(carriers),
        lock=q.sha(args.lock),
        base=args.base,
    )
    prov = dst / "input.json"
    if not prov.exists():
        q.writeonce(prov, meta)
    assert meta == json.loads(prov.read_bytes())
    pix = {}
    if args.develop:
        for t in q.D:
            keys, (x, y) = cache(t, "val", True)
            pix[t] = (c.from_uint(x, view, True), y)
    for sid in args.sources:
        s = q.D[int(sid)]
        ctx = q.PairContext(s, dst, view, args.base)
        ctx.bind(mode, (bg, carriers))
        for seed in map(int, args.seeds):
            for arm in args.arms.split(","):
                out = dst / "fit" / f"{sid}_{seed}_{arm}.json"
                if out.exists():
                    row = json.loads(out.read_bytes())
                    assert (Path(args.weights) / (row["state"] + ".pt")).stat().st_size > 0
                    if not args.develop or "dev" in row:
                        continue
                    raise FileExistsError(out)
                t0 = time.monotonic()
                state, row = ctx.build(arm, seed)
                if (
                    args.verify
                    and seed == 0
                    and arm in ("union", "direct", "union_shuffle", "change")
                ):
                    ref = json.loads((Path(args.verify) / f"{sid}_{seed}_{arm}.json").read_bytes())
                    assert row["state"] == ref["fit"]["sha256"], ("seed 0 state mismatch", arm, s)
                    assert row["production"]["targets"] == ref["info"]["label"]
                    assert row["production"]["inputs"] == ref["info"]["used"]
                    row["reproduced"] = True
                store_state(state, Path(args.weights) / (row["state"] + ".pt"))
                if args.develop:
                    assert row["view"] == view
                    dev = {}
                    for j, t in enumerate(q.D):
                        if t == s:
                            continue
                        z = predict(state, pix[t][0])
                        dev[str(j)] = dict(**metrics(pix[t], z), score_hash=c.digest(z))
                    row["dev"] = dev
                q.writeonce(out, row)
                print(
                    out.stem,
                    row["state"][:12],
                    round(time.monotonic() - t0, 1),
                    [round(v["r1"] * 100, 2) for v in row.get("dev", {}).values()],
                    flush=True,
                )
                del state
        del ctx
    print("complete", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lock", default="decision.json")
    ap.add_argument("--set", default="cif336")
    ap.add_argument("--out", default="transfer")
    ap.add_argument("--base", default="real", choices=["real", "mix"])
    ap.add_argument("--weights", default="snapshots")
    ap.add_argument("--arms", default="change,direct,shuffle")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--sources", default="01234")
    ap.add_argument("--develop", action="store_true")
    ap.add_argument("--verify", default=None)
    run(ap.parse_args())
