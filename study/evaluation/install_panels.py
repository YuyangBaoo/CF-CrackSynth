"""Unpack provider-aligned, checksum-protected numerical panels. No model access."""

from pathlib import Path
import hashlib, json, sys, zipfile, shutil


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(archives, out, record, groups):
    assert record["lock"] == sha(Path("lock.json"))
    assert len(set(groups)) == len(groups)
    for g in groups:
        assert g in ("bridge", "uk", "nccd", "lsu")
        dest = out / g
        assert not dest.exists()
        info = record["test"][g]
        a = archives / (g + "_panel.zip")
        assert sha(a) == info["archive"]
        with zipfile.ZipFile(a) as z:
            members = [
                f"{g}/{k}.npy" for k in ["x", "hw", "pos"] + (["void"] if g == "bridge" else [])
            ] + [g + "/manifest.json"]
            assert sorted(z.namelist()) == sorted(members)
            dest.mkdir(mode=0o700)
            for f in members:
                with z.open(f) as rd, (out / f).open("xb") as wr:
                    shutil.copyfileobj(rd, wr, length=2**20)
        manifest = dest / "manifest.json"
        assert sha(manifest) == info["manifest"]
        m = json.loads(manifest.read_bytes())
        assert m["collection"] == g and m["n"] == info["n"]
        for name, h in m["files"].items():
            assert sha(dest / (name + ".npy")) == h
        for name, h in info["reference"].items():
            assert sha(dest / name) == h
        print("panel", g, m["n"], len(set(m["groups"])), sha(manifest), flush=True)


if __name__ == "__main__":
    unpack(
        Path(sys.argv[1]), Path("panels"), json.loads(Path("data.json").read_bytes()), sys.argv[2:]
    )
