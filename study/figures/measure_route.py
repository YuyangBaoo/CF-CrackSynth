"""Inspect the matched training example. All inputs are pre-existing, unaltered data.
Measure both score maps on the two training views as one batch, with the
recorded seed-0 Insert checkpoint. No test image or target annotation is read.
"""

from pathlib import Path
import argparse
import json
import hashlib
import sys

import numpy as np


def real_cost(q, p):
    u = np.sort(q)
    prefix = np.r_[0.0, u.cumsum()]
    lo = np.searchsorted(u, p)
    left = p * lo - prefix[lo]
    right = prefix[-1] - prefix[lo] - (len(u) - lo) * p
    return float((left + right).mean() / len(u))


def summarize(q, p, valid):
    loc = np.flatnonzero(valid)
    q = q[valid].astype("float64")
    p = p[valid].astype("float64")
    chosen = [int(np.argmin(q)), int(np.argmax(q))]
    u, v = q[chosen], p[chosen]
    paired = float(np.mean(np.abs(u - v)))
    crossed = float(np.mean(np.abs(u - v[::-1])))
    random = float(np.mean(np.abs(u[:, None] - v[None, :])))
    assert abs(random - (paired + crossed) / 2) < 1e-10
    assert abs(random - real_cost(u, v)) < 1e-10
    expected = real_cost(q, p)
    assert abs(expected - real_cost(p, q)) < 1e-10
    return dict(
        xy=[[int(i % 256), int(i // 256)] for i in loc[chosen]],
        q=u.tolist(),
        p=v.tolist(),
        aligned=paired,
        crossed=crossed,
        mean=random,
        n=len(loc),
        observed=float(np.mean(np.abs(q - p))),
        expected=expected,
    )


def measure(core, models, folder, maps=None):
    sys.path.insert(0, str(core))
    import anchors
    import trainlab
    import ruler
    import material

    route = models / "A/crackls315_to_cfd"
    with np.load(folder / "training_arrays.npz", allow_pickle=False) as item:
        fields = ["images", "core", "support", "nuisance", "placement", "edge"]
        digest = hashlib.sha256(
            b"".join(item[name].tobytes() for name in fields)
        ).hexdigest()
        records = trainlab.read(route / "rank.json")["draws"]
        accepted = [a for a in records if a["status"] == "accepted"]
        pair = accepted[28]
        assert digest == pair["fingerprint"]
        assert (pair["bg"], pair["source"]) == (
            "cfd/train/000054",
            "crackls315/train/000074",
        )
        assert pair["seed"] == 2061
        anchors.setup(0)
        fit = trainlab.read(route / "v6_unlinked/0.json")
        net = ruler.prepnet(trainlab.get_state(models, fit["model"]))
        q, p = material.predict(net, item["images"][:2], batch=2)
        assert q.shape == p.shape == (256, 256)
        active = item["placement"] & ~item["support"]
        if maps is not None:
            with maps.open("xb") as handle:
                np.savez_compressed(handle, q=q, p=p)
        z = summarize(q, p, active)
        assert z["n"] == 62225
        return dict(fingerprint=digest, state=fit["model"], **z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ["core", "models", "pair", "out"]:
        parser.add_argument(label, type=Path)
    parser.add_argument("--maps", type=Path)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Keep assertion checks enabled.")
    data = measure(a.core, a.models, a.pair, a.maps)
    with a.out.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2)
    print("Verified pair 29 and recorded assignment costs.")
