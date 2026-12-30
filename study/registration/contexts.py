"""No validation choices are made here. Only training inputs and the source operating point.
Uses the real-only starts created by the public grouped procedure and optionally the
previously declared source plus CSF-4000 starts for a sensitivity analysis.
"""

import os, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
import anchors, material as m, matrix, scenes, intervention as it, fastscore
import paired_changes as c
from pilot import cache, old, predict

D = m.D
COMMON = ("direct", "shuffle", "change")
FEASIBLE = (
    "union",
    "union_shuffle",
    "union_local",
    "union_nolog",
    "union_noratio",
    "union_pos",
    "union_nopoint",
    "union_masked",
    "union_shuffle_masked",
    "union_single",
    "union_kl",
    "direct_masked",
    "direct_screened",
    "union_fixed",
    "direct_fixed",
)
AUX = ("local", "unsigned", "no_agreement", "no_point", "one_trace", "cross")
LEGACY = ("source", "H", "v6_unlinked", "v6", "st", "replay")
ROOT = Path(os.environ.get("PAIR_STUDY_ROOT", ".."))


def sha(x):
    return hashlib.sha256(Path(x).read_bytes()).hexdigest()


def writeonce(p, record):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_suffix(p.suffix + ".part")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(record, f, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if p.exists():
        raise FileExistsError(p)
    tmp.rename(p)


def selected(lock):
    out = json.loads(Path(lock).read_bytes())
    if (
        out["selected"] not in ("rgb", "top", "hybrid")
        or not out["views"][out["selected"]]["qualify"]
    ):
        raise ValueError("Development gate failed")
    return out["selected"]


def start(s, seed, b="real"):
    if b == "real":
        return __import__("startup").load(ROOT / "A" / s / str(seed))[0]
    elif b == "mix":
        d = ROOT / "mix_v2/mix/source" / s
        meta = json.loads((d / (str(seed) + ".json")).read_bytes())
        w = d / (str(seed) + ".pt")
        assert sha(w) == meta["checkpoint"]
        ck = torch.load(w, map_location="cpu", weights_only=True)
        assert anchors.state_hash(ck) == meta["training"]["sha256"]
        return ck
    raise ValueError(b)


def calibration_set(s, mode):
    keys, (x, y) = cache(s, "val", True)
    return scenes.ids_digest(keys), c.from_uint(x, mode, True), y


def calibrate(state, cal):
    dig, x, y = cal
    a = predict(state, x)
    return dict(**fastscore.calibrate(y, a), uid_digest=dig)


def common_support():
    d = ROOT / "cif_rgb"
    items = {v["uid"]: v for v in json.loads((d / "rgb.json").read_bytes())}
    ids, im = matrix.cache_cif(d)
    eligible = [
        k for k, uid in enumerate(ids) if min(items[uid]["width"], items[uid]["height"]) >= 1024
    ]
    assert len(ids) == 380 and len(eligible) == 336
    for i in eligible:
        r = items[ids[i]]
        y, x, h, w = r["crop"]
        assert x >= 0 and y >= 0 and x + w <= r["width"] and y + h <= r["height"] and h == w == 1024
    return c.choose([ids[k] for k in eligible], im[eligible])


def support(t):
    if t == "tutproxy":
        return c.choose(*cache("tut_crack", "proxy", False))
    if t == "cif336":
        return common_support()
    if t in D:
        return c.choose(*cache(t, "train", False))
    raise ValueError(t)


class PairContext:
    def __init__(self, s, dst, view, initial="real"):
        self.s = s
        self.srcids, self.xy = cache(s, "train", True)
        self.anchor = {i: start(s, i, initial) for i in range(3)}
        self.view = view
        self.base = initial
        self.dst = Path(dst)
        self.net = m.model()
        self.cal = {view: calibration_set(s, view)}
        if view != "rgb":
            self.cal["rgb"] = calibration_set(s, "rgb")
        self.edt = c.basis(self.xy[1])
        self.clear()

    def clear(self):
        self.rgb = None
        self.a = None
        self.y = None
        self.bank = None
        self.pt = None
        self.extent = None
        self.safe = None
        self.h = None
        self.id = None

    def bind(self, t, carrier=None):
        self.clear()
        assert t != self.s
        self.t = t
        self.id, self.rgb = support(t) if carrier is None else carrier
        assert not (set(self.srcids) & set(self.id)) and len(self.id) == len(self.rgb) == 64
        self.ids = scenes.ids_digest(self.id)

    def teacher(self):
        if self.bank is not None:
            return
        try:
            self.bank, self.log = scenes.bank(
                self.rgb, self.id, self.xy[1], self.srcids, self.anchor, K=64
            )
        except RuntimeError as e:
            if not ("no eligible image" in str(e) or "QC bank incomplete" in str(e)):
                raise
            self.bank = []
            self.log = dict(status="source fallback", reason=str(e), digest="no_bank")
        f = self.dst / "teachers" / f"{self.base}_{self.s}_{self.t}.json"
        if not f.exists():
            writeonce(f, self.log)
        else:
            assert json.loads(f.read_bytes())["digest"] == self.log["digest"]

    def pairs(self, seed, once, fixed=False):
        if (seed, once, fixed) != self.pt:
            self.a = None
            self.y = None
            x, y, e = c.shocks(self.rgb, self.edt, seed, keep=once, with_support=True)
            if fixed:
                stream = it.epochs(64, 800, 70211 + seed)
                idx = np.argsort(stream[:64])[stream]
                x, y, e = x[idx], y[idx], e[idx]
            self.extent = e
            self.a, self.y = c.from_uint(x, self.view), y
            self.h = dict(
                full_rgb=c.digest(x),
                inputs=c.digest(self.a),
                targets=c.digest(y),
                support=c.digest(e),
                fixed=fixed,
                carrier_digest=self.ids,
                once=once,
            )
            self.pt = (seed, once, fixed)
        return self.a, self.y

    def build(self, arm, seed):
        rawarm = arm.removesuffix("_raw")
        assert rawarm == arm or rawarm in LEGACY
        mode = "rgb" if rawarm != arm else self.view
        initial = self.anchor[seed]
        meta = dict(
            source=self.s,
            target=self.t,
            seed=seed,
            arm=arm,
            view=mode,
            base=self.base,
            anchor=anchors.state_hash(initial),
            carrier_digest=self.ids,
            source_digest=scenes.ids_digest(self.srcids),
        )
        if rawarm == "source":
            state = initial
        elif rawarm in LEGACY:
            if self.t in D and self.base == "real":
                state = old(self.s, self.t, rawarm, seed)
                if state is None:
                    raise ValueError(("Missing historical checkpoint", meta))
                meta["comparison"] = "historical controls from original 64-item screen"
            else:
                self.teacher()
                if len(self.bank):
                    state, meta["fit"] = it.adapt(initial, self.xy, self.bank, seed, rawarm)
                else:
                    state = initial
                meta["teacher"] = self.log["digest"]
                meta["comparison"] = "eligible subset of 64 RGB carriers, historical renderer"
        elif arm in COMMON + AUX + FEASIBLE:
            x, y = self.pairs(seed, arm in ("one_trace", "union_single"), arm.endswith("_fixed"))
            protect = None
            if arm == "direct_screened":
                if self.safe is None:
                    probs = scenes.get_preds(self.anchor[0], self.rgb, True, "cuda")
                    self.safe = torch.as_tensor(
                        np.stack([scenes.safe(v) for v in probs]), device="cuda"
                    )[:, None]
                    assert self.safe.dtype == torch.bool and self.safe.shape == (64, 1, 256, 256)
                protect = self.safe[it.epochs(64, 800, 70211 + seed)]
                meta["eligible"] = float(protect.float().mean())
            state, meta["fit"] = c.fit(
                self.net, initial, self.xy, x, y, seed, arm, extent=self.extent, safe=protect
            )
            meta["production"] = self.h.copy()
        else:
            raise ValueError(arm)
        meta["state"] = anchors.state_hash(state)
        if (
            self.t in D
            and self.base == "real"
            and self.view != "hybrid"
            and seed == 0
            and rawarm == arm
            and arm in COMMON + ("source", "v6")
        ):
            key = f"{D.index(self.s)}{D.index(self.t)}_{self.view}_{arm}"
            screen = json.loads((Path("val20") / (key + ".json")).read_bytes())
            assert screen["hash"] == meta["state"], (key, "reproduction")
            if arm in COMMON:
                assert (
                    screen["bank"] == self.h["full_rgb"] and screen["labels"] == self.h["targets"]
                )
            meta["reproduced"] = True
        meta["source_val"] = calibrate(state, self.cal[mode])
        return state, meta
