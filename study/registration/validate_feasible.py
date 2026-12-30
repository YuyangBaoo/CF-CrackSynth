"""One-seed feasibility validation on each of twenty grouped transfers, with no test access."""

import json, sys, time
from pathlib import Path
import numpy as np
import torch
import material as m, anchors, fastscore as fs, scenes, intervention as it
import paired_changes as c
import contexts as q
import pilot
from range_trial import apply
import multirange as mv


def run(folder, temp):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    tmp = Path(temp)
    tmp.mkdir(exist_ok=True, parents=True)
    a = json.loads(Path("expansion.json").read_bytes())
    assert a["id"] == "feasible-label-expansion-02"
    anchors.setup(0)
    dev = {}
    for ti in range(5):
        _, (x, y) = pilot.cache(m.D[ti], "val", True)
        signal = c.from_uint(x, "hybrid", True)
        assert np.array_equal(signal, mv.bank(x, ["hybrid"])["hybrid"])
        dev[ti] = (signal, y)
    for si in [0, 3, 1, 4, 2]:
        s = m.D[si]
        names, xy = pilot.cache(s, "train", True)
        base = q.start(s, 0)
        model = m.model()
        priors = c.basis(xy[1])
        for ti in [1, 4, 3, 0, 2]:
            if si == ti:
                continue
            t = m.D[ti]
            ids, images = q.support(t)
            x, y = dev[ti]
            raw, mask = c.shocks(images, priors, 0)
            bank = c.from_uint(raw, "hybrid")
            if si == 0 and ti == 1:
                assert torch.equal(apply(raw, "hybrid"), bank)
            stats = dict(
                full_rgb=c.digest(raw),
                inputs=c.digest(bank),
                targets=c.digest(mask),
                carrier_digest=scenes.ids_digest(ids),
            )
            check = json.loads(Path("val20", f"{si}{ti}_rgb_change.json").read_bytes())
            assert check["bank"] == stats["full_rgb"] and check["labels"] == stats["targets"]
            for arm in ("union", "direct", "union_shuffle"):
                dest = folder / f"{si}{ti}_{arm}.json"
                if dest.exists():
                    continue
                begin = time.monotonic()
                state, meta = c.fit(model, base, xy, bank, mask, 0, arm)
                logits = pilot.predict(state, x, False)
                score = fs.metrics(y, logits)
                np.save(tmp / (dest.stem + ".npy"), logits, allow_pickle=False)
                result = dict(
                    source=s,
                    target=t,
                    arm=arm,
                    seed=0,
                    config=q.sha("expansion.json"),
                    train=meta,
                    production=stats,
                    r1=score["budgets"]["0.01"]["recall"],
                    ap=score["ap"],
                    score_sha=c.digest(logits),
                )
                q.writeonce(dest, result)
                print(
                    dest.stem,
                    round(result["r1"] * 100, 2),
                    round(result["ap"] * 100, 2),
                    round(time.monotonic() - begin, 1),
                    flush=True,
                )
                del state, logits
            del raw, mask, bank
        del model, base, xy, priors
    print("complete", flush=True)


if __name__ == "__main__":
    run(*sys.argv[1:])
