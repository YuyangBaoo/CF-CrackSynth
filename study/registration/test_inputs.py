"""Read the already exposed historical test splits only after locking the method."""

import json, sys, argparse
from pathlib import Path
import numpy as np
import scorelab as ev
import material as m
import contexts as q


def run(z, folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    for t in q.D:
        d = ev.items(z, t, "test")
        meta = dict(
            role=d["role"], ids=d["ids"], parents=d["parents"], hash256=ev.hashlib256(d["y"])
        )
        prior = q.ROOT / "retrospective_scores" / (t + "_sample.json")
        if prior.exists():
            assert meta == json.loads(prior.read_bytes())
        assert len(set(meta["ids"])) == len(meta["ids"]) and len(meta["parents"]) == len(
            meta["ids"]
        )
        for k in ("rgb", "y", "ref"):
            path = folder / (t + "." + k + ".npy")
            if path.exists():
                assert np.array_equal(d[k], np.load(path, mmap_mode="r", allow_pickle=False))
            else:
                with path.open("xb") as f:
                    np.save(f, d[k], allow_pickle=False)
        name = folder / (t + "_sample.json")
        if name.exists():
            assert json.loads(name.read_bytes()) == meta
        else:
            q.writeonce(name, meta)
        print(t, len(d["ids"]), len(set(d["parents"])), meta["hash256"][:12], flush=True)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("parts")
    args.add_argument("--decision", default="decision.json")
    args.add_argument("--out", default="exposed")
    a = args.parse_args()
    print(q.selected(a.decision))
    f, z = m.open_archive(a.parts)
    with f, z:
        run(z, a.out)
