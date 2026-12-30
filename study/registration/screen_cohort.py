"""Canonical native RGB screen. No labels, predictions, or model outputs enter eligibility."""

from pathlib import Path
import hashlib, json, sys
from PIL import Image
import numpy as np
from past_support import color_key, sketch
from retrieve_cohort import sha


def raw(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def save_new(path, x):
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        json.dump(x, f, sort_keys=True, allow_nan=False, indent=1)


def identifier(folder):
    return sha(Path(folder) / "manifest.json")


class Input:
    def __init__(self, uid, collection, rgb, group=None, meta=None):
        assert rgb.mode == "RGB"
        self.uid = uid
        self.collection = collection
        self.group = uid if group is None else group
        self.full_size = (rgb.height, rgb.width)
        self.key = color_key(rgb)
        self.small = sketch(rgb)
        self.x = np.asarray(rgb.resize((256, 256), Image.Resampling.BILINEAR), np.uint8)
        self.meta = meta

    def record(self):
        return dict(
            id=self.uid,
            digest=self.key,
            small=raw(self.small),
            size=self.full_size,
            group=self.group,
            grid=raw(self.x),
            source=self.meta,
        )


def cosine(x):
    v = x.astype(np.float64)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1.0e-8)


class Prior:
    def __init__(self, file, lock="lock.json"):
        meta = json.loads(Path(lock).read_bytes())["prior"]
        with np.load(file, allow_pickle=False) as z:
            for key, h in meta["descriptors"].items():
                if raw(z[key]) != h:
                    raise ValueError("indexed history " + key)
            self.ids = z["ids"].tolist()
            self.digest = z["digest"].tolist()
            self.small = cosine(z["small"])
        assert (
            len(self.ids) == meta["count"] == 8987
            and len(set(self.digest)) == meta["unique_rgb"] == 8979
        )
        self.initial = len(self.ids)
        self.classes = ["past"] * len(self.ids)
        self.used = dict(zip(self.digest, self.ids))
        self.log = []
        self.order = []

    def extend(self, group, items, hash_order=False, limit=None):
        if not hash_order:
            assert [v.uid for v in items] == sorted({v.uid for v in items})
        assert all(v.collection == group for v in items) and len(set(v.uid for v in items)) == len(
            items
        )
        assert group not in self.order
        self.order.append(group)
        keys = cosine(np.stack([r.small for r in items]))
        accepted = []
        previous = len(self.ids)
        for a in range(0, len(items), 256):
            if limit and len(accepted) >= limit:
                break
            stop = min(a + 256, len(items))
            refs = np.concatenate([self.small, keys[:stop]], axis=0)
            sim = keys[a:stop] @ refs.T
            for j in range(a, stop):
                if limit and len(accepted) >= limit:
                    break
                r = items[j]
                old = sim[j - a, :previous]
                k = int(old.argmax())
                v = float(old[k])
                match = self.classes[k] + "/" + self.ids[k]
                if accepted:
                    scores = sim[j - a, previous + np.array(accepted)]
                    index = int(scores.argmax())
                    if float(scores[index]) > v:
                        v = float(scores[index])
                        match = group + "/" + items[accepted[index]].uid
                same = self.used.get(r.key)
                reason = "equal" if same is not None else "similar" if v > 0.995 else "retained"
                self.log.append(
                    dict(
                        collection=group,
                        id=r.uid,
                        pixels=r.key,
                        status=reason,
                        max_cosine=v,
                        closest=hashlib.sha256(match.encode()).hexdigest(),
                        same_as=None if same is None else hashlib.sha256(same.encode()).hexdigest(),
                    )
                )
                if reason == "retained":
                    accepted.append(j)
                    self.used[r.key] = group + "/" + r.uid
        self.small = np.concatenate((self.small, keys[accepted]), axis=0)
        keep = [items[j] for j in accepted]
        self.ids.extend(v.uid for v in keep)
        self.classes.extend(group for v in keep)
        self.digest.extend(v.key for v in keep)
        assert len(self.ids) == len(self.digest) == len(self.small)
        return keep


def panel(folder, group, items):
    root = Path(folder) / group
    root.mkdir(exist_ok=False, parents=True)
    ids = [r.uid for r in items]
    assert ids == sorted(set(ids)) and all(r.collection == group for r in items)
    arrays = dict(
        x=np.stack([r.x for r in items]), hw=np.array([r.full_size for r in items], np.int32)
    )
    for k, v in arrays.items():
        assert v.shape[0] == len(items)
        with (root / (k + ".npy")).open("xb") as f:
            np.save(f, v, allow_pickle=False)
    save_new(
        root / "manifest.json",
        dict(
            collection=group,
            n=len(ids),
            ids=ids,
            groups=[r.group for r in items],
            rows=[r.record() for r in items],
            files={k: sha(root / (k + ".npy")) for k in arrays},
        ),
    )
    print(group, len(items), identifier(root), flush=True)


def support(folder, group, items):
    assert len(items) == 64
    root = Path(folder)
    root.mkdir(exist_ok=True, parents=True)
    file = root / (group + ".npz")
    ids = [v.uid for v in items]
    assert len(set(ids)) == 64
    xx = np.stack([v.x for v in items])
    with file.open("xb") as f:
        np.savez_compressed(f, id=np.array(ids), x=xx)
    save_new(
        root / (group + ".json"),
        dict(
            collection=group,
            n=len(ids),
            ids=ids,
            rows=[r.record() for r in items],
            file=sha(file),
            rgb=raw(xx),
        ),
    )
    print(group, len(items), sha(file), flush=True)
