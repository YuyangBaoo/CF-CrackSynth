"""Recompute two historical slots from the original article under the new method.
Fix the original directions, images and seed. Test labels are used only to redisplay the registered comparison.
"""

from pathlib import Path
import json, sys
import torch, numpy as np
from scipy.special import expit
import material as m, retrospective as rt, contexts as q, anchors, paired_changes as c
import generalize, intervention as it


def gather(dest):
    anchors.setup(0)
    out = {}
    for tag, name in [("01", "000800"), ("40", "000021")]:
        s, t = [m.D[int(i)] for i in tag]
        x = rt.subset(Path("exposed"), t, "hybrid")
        uid = t + "/test/" + name
        nr = x["ids"].index(uid)
        y = x["y"][nr]
        out[tag + "_meta"] = np.asarray([s, t, uid, str(nr), x["parents"][nr]])
        out[tag + "_reference"] = y
        out[tag + "_image"] = x["x"]["rgb"][nr]
        for mode in ["direct", "union", "union_shuffle", "union_self", "H", "direct_screened"]:
            family = "mechanism" if mode == "union_self" else "common"
            f = Path("past_" + family) / "scored" / (tag + "_1_" + mode + ".json")
            r = json.loads(f.read_bytes())
            assert (s, t, 1, mode) == (r["source"], r["target"], r["seed"], r["arm"])
            check = Path("mechanism/weights" if mode == "union_self" else "frozen")
            state = generalize.load_state(r, check)
            z = q.predict(state, x["x"]["hybrid"], False)
            assert c.digest(z) == r["logit_hash"] and c.digest(expit(z)) == r["score_hash"]
            cut = r["score"]["budgets"]["0.01"]
            threshold = cut["boundary_score"]
            selected = z[nr] > threshold
            tie = z[nr] == threshold
            stats = [
                np.sum(selected & y),
                np.sum(selected & ~y),
                np.sum(tie & y),
                np.sum(tie & ~y),
                np.sum(y),
            ]
            assert stats == r["equal_budget"][nr]
            out[tag + "_" + mode] = z[nr]
            out[tag + "_" + mode + "_cut"] = np.asarray([threshold, cut["tie_fraction"], r["op"]])
            print(uid, mode, "counts", *[int(z) for z in stats], flush=True)
    # Reuse the original article's CFD example as a motivating location.
    ids, (img, ref) = q.cache("cfd", "train", True)
    loc = ids.index("cfd/train/000054")
    out["old_ref"] = ref[loc]
    out["old_image"] = img[loc]
    print(ids[loc], "in new support", ids[loc] in q.support("cfd")[0], flush=True)
    # Check the training photographs selected in the new destination-specific diagnostic.
    # Store only deterministic scores and synthetic intervention masks for the CFD example, when present.
    choose, colors = q.support("cfd")
    if ids[loc] in choose:
        pos = choose.index(ids[loc])
        maskdata = next(x for x in [q.cache("crackls315", "train", True)[1][1]])
        seed = 0
        cn = c.basis(maskdata)
        aa, yy, ff = c.shocks(colors, cn, seed, with_support=True)
        v = json.loads(Path("history/fit/23_0_union.json").read_bytes())
        assert all(
            c.digest(data) == v["production"][name]
            for name, data in (("full_rgb", aa), ("targets", yy), ("support", ff))
        )
        sel = np.flatnonzero(it.epochs(64, 800, 70211 + seed) == pos)
        assert len(sel) > 0
        out["slots"] = sel
        for key, maps in [("injected", aa), ("known", yy), ("influence", ff)]:
            out[key] = maps[sel].detach().cpu().numpy()
        print("source", v["source"], "dest", v["target"], "slots", sel.tolist(), flush=True)
    with Path(dest).open("xb") as fp:
        np.savez_compressed(fp, **out)
    print("done")


if __name__ == "__main__":
    gather(sys.argv[1])
