"""Load archived weights on CPU and compare their tensor hashes with the study records."""
from pathlib import Path
from extract_release import read_manifest, verify
import argparse, csv, hashlib, io, json, zipfile

HERE = Path(__file__).resolve().parent
SOURCES = ("cracktree260", "crack500", "crackls315", "cfd", "s2ds_crack")

def state_digest(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode() + b"\0" + str(tensor.dtype).encode() + b"\0")
        h.update(str(tuple(tensor.shape)).encode() + b"\0")
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def from_reports(series):
    with (HERE / "records" / "analysis" / series / "model.csv").open(encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    for source in SOURCES:
        for seed in range(3):
            selected = [r for r in rows if r["arm"] == "anchor" and r["source"] == source
                        and int(r["seed"]) == seed and r.get("comb", "M")[0] == "M"]
            assert len({r["target"] for r in selected}) == 4
            hashes = {r["model"] for r in selected}
            assert len(hashes) == 1
            yield source, seed, hashes.pop()

def inventory(prefix, z):
    if prefix == "09":
        dev = json.loads(z.read("dev_weights.json"))
        assert len(dev) == 3
        for row in dev:
            name = row["name"]
            assert row["state_sha256"] == json.loads(z.read(name[:-3]+".json"))["sha256"]
            yield name, row["state_sha256"], row["sha256"]
        return
    for s, seed, key in from_reports({"17":"A", "18":"B", "21":"mix"}[prefix]):
        if prefix == "17":
            name = f"A/{s}/{seed}/anchor.pt"
            assert json.loads(z.read(name[:-3]+".json"))["sha256"] == key
        elif prefix == "18":
            tail = f"/{s}/csf50k_full40k/seed{seed}/best.pt"
            [name] = [n for n in z.namelist() if n.endswith(tail)]
        else:
            name = f"mix/source/{s}/{seed}.pt"
        yield name, key, None

def check(directory, manifest, prefixes):
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    import torch
    torch.set_num_threads(2)
    count = 0
    total = 0
    for prefix in prefixes:
        [name] = [n for n in manifest if n.startswith(prefix + "_")]
        p = directory / name
        verify(p, manifest[name])
        with zipfile.ZipFile(p) as z:
            seen = set()
            for path, expected, byte_hash in inventory(prefix, z):
                assert path not in seen
                payload = z.read(path)
                if byte_hash:
                    assert hashlib.sha256(payload).hexdigest() == byte_hash
                state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
                assert all(isinstance(v, torch.Tensor) and torch.isfinite(v).all() for v in state.values())
                assert state_digest(state) == expected, path
                count += 1
                total += len(state)
                seen.add(path)
                del state, payload
            assert sorted(seen) == sorted(n for n in z.namelist() if n.endswith(".pt"))
        print(name, len(seen), "verified states", flush=True)
    print("Verified", count, "states and", total, "tensors.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--bundles", choices=["09","17","18","21"], nargs="+", default=["09","17","18","21"])
    a = parser.parse_args()
    check(a.directory, read_manifest(HERE / "SHA256SUMS"), a.bundles)
