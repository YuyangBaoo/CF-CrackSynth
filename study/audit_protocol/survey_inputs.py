"""Acquisition and inputs for the fixed finite-inventory comparison.

Use the metadata roster and revision IDs as published. Nothing is sent to either
provider. No model is loaded. No summary of the labels is emitted at this stage.
Existing reference images remain private and are not part of the repository.
"""

from pathlib import Path
import hashlib, zipfile, io, json, csv, sys, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from one_identity import digest, save, load
from native_scores import encode_mask, owners
from one_reader import prior
from screen_cohort import Input, panel

TUNNEL = "d7f60e61914776221f38208d5064a0246887ef4e"
SZ = "5e0d8ace8b7bf11f84e6e56519530bff80ea9f6a"
HF = (
    "https://huggingface.co/datasets/shiweiluo99/tunnel-crack-segmentation-dataset/resolve/"
    + TUNNEL
    + "/"
)
GH = "https://codeload.github.com/symeng4442/SZCrack/zip/" + SZ
STUDY = "c12b762b4c357a3e3fa8ceb68eeb7e24ad352a458c7f2f38a9bdb28adb522993"
FOLLOW = "a46486bcdde6897c26110b64d1eb975082e4978e4d2dfe9593e02691ea07e61e"
DRAW = {"tunnel": 918744, "sz": 918745}


def roster():
    assert (
        digest("audit_roster.csv")
        == "9326173a7c3ac072e5058704b9cfdea72e95ba4f3b08176b9dd09c5763fe466e"
    )
    with open("audit_roster.csv", encoding="utf-8", newline="") as f:
        allrows = list(csv.DictReader(f))
    assert len(allrows) == 1758
    for k, n in [("tunnel", 292), ("sz", 1466)]:
        v = [r for r in allrows if r["collection"] == k]
        assert len(v) == n and len({i["uid"] for i in v}) == n
        for r in v:
            for t in ("image", "mask"):
                assert ".." not in r[t] and not r[t].startswith("/") and "\\" not in r[t]
    return allrows


def verify(r, k, buf):
    assert int(r[k + "_size"]) == len(buf)
    if r["collection"] == "sz":
        h = hashlib.sha1(b"blob " + str(len(buf)).encode("ascii") + b"\0" + buf).hexdigest()
    else:
        h = hashlib.sha256(buf).hexdigest()
    assert h == r[k + "_id"], r[k]


def download(url, dest, limit, fn):
    if dest.exists():
        fn(dest)
        return
    temp = dest.with_suffix(dest.suffix + ".part")
    if temp.exists():
        # Preserve an interrupted client transfer for diagnosis.
        temp = temp.with_name(temp.name + "." + str(time.time_ns()))
    for i in range(5):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "CPENG-reproducibility/1"})
            with urllib.request.urlopen(req, timeout=110) as resp, temp.open("xb") as h:
                assert resp.geturl().startswith("https://")
                while True:
                    b = resp.read(2**20)
                    if not b:
                        break
                    h.write(b)
                    assert h.tell() <= limit
            fn(temp)
            assert not dest.exists()
            temp.rename(dest)
            return
        except OSError as exc:
            if i == 4:
                raise
            print(dest.name, type(exc).__name__, "retry", i + 1, flush=True)
            if temp.exists():
                temp = temp.with_name(dest.name + ".part." + str(time.time_ns()))
            time.sleep(2**i)
    raise RuntimeError(dest)


def checkzip(p, rows):
    with zipfile.ZipFile(p) as z:
        assert len(z.namelist()) == len(set(z.namelist()))
        for r in rows:
            for t in ("image", "mask"):
                key = "SZCrack-" + SZ + "/" + r[t]
                assert z.getinfo(key).file_size == int(r[t + "_size"])
                verify(r, t, z.read(key))


def fetch(key, folder):
    rows = [r for r in roster() if r["collection"] == key]
    home = Path(folder) / key
    home.mkdir(exist_ok=True, parents=True)
    if key == "sz":
        p = home / "archive.zip"
        download(GH, p, 810 * 1024**2, lambda path: checkzip(path, rows))
        print(key, p.stat().st_size, digest(p), flush=True)
    else:
        assert key == "tunnel"

        def one(v):
            r, k = v
            url = HF + urllib.parse.quote(r[k], safe="/") + "?download=true"
            loc = home / (r[k + "_id"] + ".bmp")
            download(url, loc, int(r[k + "_size"]), lambda p: verify(r, k, p.read_bytes()))

        pairs = {}
        for r in rows:
            for k in ("image", "mask"):
                pairs.setdefault(r[k + "_id"], (r, k))
        print(len(pairs), "unique files", flush=True)
        with ThreadPoolExecutor(4) as pool:
            for i, _ in enumerate(pool.map(one, pairs.values()), 1):
                if i % 40 == 0 or i == len(pairs):
                    print(key, i, len(pairs), flush=True)
        for r in rows:
            for k in ("image", "mask"):
                verify(r, k, (home / (r[k + "_id"] + ".bmp")).read_bytes())


def integrated(inputs, decoded, panels):
    assert digest("one_lock.json") == STUDY
    root = Path(panels)
    assert digest(root / "roster.json") == FOLLOW
    receipt = load(root / "roster.json")
    assert digest("one_roster.csv") == receipt["roster"]
    with open("one_roster.csv", encoding="utf-8-sig", newline="") as f:
        old = list(csv.DictReader(f))
    history = prior(decoded, load("one_lock.json"))
    for name in ("concrete", "distress"):
        [rec] = [r for r in load("one_sources.json") if r["collection"] == name]
        path = Path(inputs) / name / rec["name"]
        assert digest(path) == receipt["archives"][name]
        items = []
        with zipfile.ZipFile(path) as z:
            for r in old:
                if r["collection"] == name:
                    with Image.open(io.BytesIO(z.read(r["image"]))) as im:
                        items.append(Input(r["uid"], name, im.convert("RGB")))
        got = history.extend(name, items)
        manifest = root / name / "manifest.json"
        assert digest(manifest) == receipt["test"][name]["manifest"]
        assert [(r.uid, r.key) for r in got] == [
            (t["id"], t["digest"]) for t in load(manifest)["rows"]
        ]
        if name == "distress":
            [v] = [r for r in items if r.uid not in {r.uid for r in got}]
            assert v.uid == "C_00831"
            # Include even the earlier near-duplicate in the comparison index.
            from screen_cohort import cosine

            history.ids.append(v.uid)
            history.digest.append(v.key)
            history.classes.append(name)
            history.used[v.key] = name + "/" + v.uid
            history.small = np.concatenate((history.small, cosine(np.stack([v.small]))))
    assert len(history.ids) == 16300
    history.log = []
    return history


def binary(im):
    if "A" in im.getbands():
        assert im.getchannel("A").getextrema() == (255, 255)
    x = np.asarray(im.convert("RGB"))
    if not (np.array_equal(x[..., 0], x[..., 1]) and np.array_equal(x[..., 1], x[..., 2])):
        raise ValueError("Colored labels require a separate coding decision")
    a = x[..., 0]
    # Strict monochrome. Fails closed on color, soft opacity or mixed encodings.
    if np.all((a == 0) | (a == 255)):
        return a == 255
    if np.all((a == 0) | (a == 1)):
        return a == 1
    raise ValueError("Unexpected label encoding")


def addresses(hw, seed):
    n = hw.astype(np.int64).prod(axis=1)
    start = np.r_[0, n.cumsum()]
    flat = np.random.Generator(np.random.PCG64(seed)).integers(0, int(start[-1]), size=2048)
    i = np.searchsorted(start, flat, side="right") - 1
    sites = flat - start[i]
    cell = np.full(len(flat), -1, dtype=np.int32)
    for j in np.unique(i):
        q = i == j
        h, w = hw[j]
        y, x = np.divmod(sites[q], w)
        cell[q] = int(j) * 65536 + owners(h)[y] * 256 + owners(w)[x]
    assert cell.min() >= 0 and cell.max() < len(n) * 65536
    return cell, i, sites


def side(root, base, history, key, rows):
    lab = Path(base) / key
    z = zipfile.ZipFile(lab / "archive.zip") if key == "sz" else None

    def read(r, t):
        if z:
            buf = z.read("SZCrack-" + SZ + "/" + r[t])
        else:
            buf = (lab / (r[t + "_id"] + ".bmp")).read_bytes()
        verify(r, t, buf)
        return Image.open(io.BytesIO(buf))

    byname = {r["uid"]: r for r in rows}
    items = []
    for r in rows:
        with read(r, "image") as im:
            if key == "tunnel":
                assert im.size == (256, 256)
            else:
                assert sorted(im.size) == [1024, 1280]
            meta = {"origin": r["origin"], "fold": r["fold"]}
            s = Input(r["uid"], key, im.convert("RGB"), r["block"], meta)
            items.append(s)
    kept = history.extend(key, items)
    assert len(kept) > 1
    panel(root, key, kept)
    dest = root / key
    hw = np.load(dest / "hw.npy", allow_pickle=False)
    selected = np.array([q.meta["fold"] == "inspect" for q in kept], bool)
    assert selected.any() and (~selected).any()
    drawn = {}
    for scope, idx, seed in [
        ("all", np.arange(len(kept)), DRAW[key]),
        ("inspect", np.flatnonzero(selected), DRAW[key] + 100),
    ]:
        nums, i, offset = addresses(hw[idx], seed)
        drawn[scope] = (nums, idx[i], offset, np.zeros(2048, bool), seed)
    pos = np.empty((len(kept), 256, 256), np.uint16)
    for j, datum in enumerate(kept):
        r = byname[datum.uid]
        with read(r, "mask") as im:
            assert (im.height, im.width) == datum.full_size, r["uid"]
            y = binary(im)
        pos[j] = encode_mask(y)
        for nums, images, site, bit, seed in drawn.values():
            q = images == j
            bit[q] = y.ravel()[site[q]]
    if z:
        z.close()
    with (dest / "pos.npy").open("xb") as f:
        np.save(f, pos, allow_pickle=False)
    report = {
        "manifest": digest(dest / "manifest.json"),
        "n": len(kept),
        "inspect": int(selected.sum()),
        "reference": {"pos.npy": digest(dest / "pos.npy")},
    }
    for scope, (nums, images, site, bit, seed) in drawn.items():
        name = "probes.npz" if scope == "all" else "inspect.npz"
        with (dest / name).open("xb") as f:
            np.savez(f, ids=nums, labels=bit, seed=np.array(seed, np.int64))
        report["reference"][name] = digest(dest / name)
    return report


def build(out, base="inputs", decoded="decoded", panels="new_panels"):
    index = integrated(base, decoded, panels)
    rows = roster()
    dest = Path(out)
    dest.mkdir(exist_ok=False)
    report = dict(test={}, history=len(index.ids), roster=digest("audit_roster.csv"), prior=FOLLOW)
    for key in ("tunnel", "sz"):
        report["test"][key] = side(
            dest, base, index, key, [r for r in rows if r["collection"] == key]
        )
    with (dest / "eligibility.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=index.log[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(index.log)
    report["eligibility"] = digest(dest / "eligibility.csv")
    save(dest / "record.json", report)
    print("record", digest(dest / "record.json"), flush=True)


if __name__ == "__main__":
    command = sys.argv[1]
    if command == "fetch":
        fetch(*sys.argv[2:])
    elif command == "build":
        build(*sys.argv[2:])
    elif command == "prior":
        print(len(integrated(*sys.argv[2:]).ids))
    else:
        raise ValueError(command)
