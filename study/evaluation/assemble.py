"""Assemble the predeclared panels before scoring. Input folders contain pre-checked rasters.
Screen the entire evaluation roster in fixed order before comparing carrier images.
The programme with --audit-only checks candidate descriptors without changing selection.
"""

from pathlib import Path
import json, sys, argparse, zipfile, csv, time, os, hashlib
import numpy as np
from screen_cohort import Prior, raw, sha, save_new, cosine
from types import SimpleNamespace

roles = {"bridge": 975, "uk": 100, "nccd": 5388, "lsu": 112}


class Cache:
    def __init__(self, base, group):
        self.path = Path(base) / group
        self.name = group
        self.data = json.loads((self.path / "raw.json").read_bytes())
        assert self.data["collection"] == group
        self.rows = self.data["rows"]
        self.arrays = {}
        for k, h in self.data["files"].items():
            f = self.path / (k + ".npy")
            if sha(f) != h:
                raise ValueError((f, "hash"))
            self.arrays[k] = np.load(f, mmap_mode="r", allow_pickle=False)
        self.input = []
        for j, r in enumerate(self.rows):
            small = self.arrays["small"][j]
            assert raw(small) == r["small"] and tuple(self.arrays["hw"][j]) == tuple(r["size"])
            self.input.append(
                SimpleNamespace(
                    uid=r["id"], collection=group, key=r["digest"], small=small, index=j
                )
            )
        self.n = len(self.input)
        assert self.n == len(set(r.uid for r in self.input))
        if group in roles:
            assert self.n == roles[group]
        else:
            assert self.n >= 64 and group.endswith("_support")

    def unpack(self, group, selected, out):
        dest = out / group
        dest.mkdir(parents=True, exist_ok=False)
        ix = np.asarray([r.index for r in selected], np.int32)
        rows = [self.rows[k] for k in ix]
        n = len(rows)
        ids = [r["id"] for r in rows]
        assert ids == sorted(set(ids))
        files = {}
        gt = {}
        for k, arr in self.arrays.items():
            if k == "small":
                continue
            file = dest / (k + ".npy")
            if n == len(arr) and np.array_equal(ix, np.arange(n)):
                # Use a fresh numerical file for each final array. No dependence on links.
                import shutil

                shutil.copyfile(self.path / (k + ".npy"), file)
                assert sha(file) == self.data["files"][k]
            else:
                abc = np.lib.format.open_memmap(file, "w+", arr.dtype, (n,) + arr.shape[1:])
                for j in range(0, n, 128):
                    abc[j : j + 128] = arr[ix[j : j + 128]]
                abc.flush()
                del abc
            if k in ("x", "hw"):
                files[k] = sha(file)
            else:
                gt[file.name] = sha(file)
        assert "pos.npy" in gt
        assert ("void.npy" in gt) == (group == "bridge")
        assert all(
            raw(t) == r["grid"]
            for t, r in zip(
                np.load(dest / "x.npy", allow_pickle=False, mmap_mode="r"), rows, strict=True
            )
        )
        manifest = dict(
            collection=group,
            n=n,
            ids=ids,
            groups=[r["group"] for r in rows],
            rows=rows,
            files=files,
        )
        save_new(dest / "manifest.json", manifest)
        rec = dict(
            n=n, full_provider_roster=self.n, reference=gt, manifest=sha(dest / "manifest.json")
        )
        archive = out / (group + "_panel.zip")
        with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
            for f in sorted(dest.glob("*")):
                z.write(f, f"{group}/{f.name}")
        print(group, "verified", n, "of", self.n, archive.stat().st_size, flush=True)
        rec["archive"] = sha(archive)
        return rec

    def support(self, group, selected, out):
        assert self.name == group + "_support"
        assert len(selected) == 64
        ids = [r.uid for r in selected]
        assert len(set(ids)) == 64
        h = lambda u: hashlib.sha256(("pairs/dec30/" + u).encode()).hexdigest()
        assert ids == sorted(ids, key=h)
        xx = self.arrays["x"][[v.index for v in selected]]
        dest = out / (group + "_train.npz")
        with dest.open("xb") as f:
            np.savez_compressed(f, id=ids, x=xx)
        print(group, "training", len(ids), flush=True)
        return dict(
            n=len(ids),
            ids=hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
            rgb=raw(xx),
            file=sha(dest),
            names=ids,
        )


def holdout(ref, base, groups, full, dest):
    panels = {}
    additional = []
    for group in groups:
        frame = Cache(base, group)
        chosen = ref.extend(group, frame.input)
        omitted = {v.index for v in chosen}
        print(group, frame.n, len(chosen), flush=True)
        additional.extend([z for z in frame.input if z.index not in omitted])
        if full:
            panels[group] = frame.unpack(group, chosen, dest)
    # All test frames including discarded ones must be absent from the support selection.
    if additional:
        ref.small = np.concatenate(
            [ref.small, cosine(np.stack([r.small for r in additional]))], axis=0
        )
        for v in additional:
            ref.ids.append(v.uid)
            ref.classes.append(v.collection)
            ref.used[v.key] = v.collection + "/" + v.uid
            ref.digest.append(v.key)
    return panels


def main(args):
    assert sha("lock.json") == args.sha
    ref = Prior(args.past)
    dest = Path(args.out)
    if not args.audit_only:
        dest.mkdir(exist_ok=False)
    groups = [t for t in roles if (Path(args.base) / t / "raw.json").exists()]
    if not args.audit_only:
        assert groups == list(roles)
    panels = holdout(ref, args.base, groups, not args.audit_only, dest)
    adapted = {}
    for d in ("bridge", "lsu"):
        tag = d + "_support"
        if args.audit_only and not (Path(args.base) / tag / "raw.json").is_file():
            continue
        a = Cache(args.base, tag)
        eligible = ref.extend(tag, a.input, hash_order=True, limit=64)
        print("passing", tag, len(eligible), flush=True)
        if not args.audit_only:
            adapted[d] = a.support(d, eligible, dest)
    print(
        "omitted",
        [
            (r["collection"], r["id"], r["status"], round(r["max_cosine"], 5))
            for r in ref.log
            if r["status"] != "retained"
        ][:26],
        flush=True,
    )
    if args.audit_only:
        return
    csvpath = dest / "eligibility.csv"
    with csvpath.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ref.log[0]))
        w.writeheader()
        w.writerows(ref.log)
    report = dict(
        lock=args.sha,
        test=panels,
        support=adapted,
        screen=sha(csvpath),
        provider=sha("cohort.json"),
    )
    save_new(dest / "data.json", report)
    print(sha(dest / "data.json"), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("sha")
    ap.add_argument("--base", default="decoded")
    ap.add_argument("--past", default="past.npz")
    ap.add_argument("--out", default="panels")
    ap.add_argument("--audit-only", action="store_true")
    main(ap.parse_args())
