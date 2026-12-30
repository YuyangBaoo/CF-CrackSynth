"""Archive state dictionaries and the corresponding training records.
Each file is verified against the tensor digest in the training run."""

from pathlib import Path
import json, hashlib, zipfile, sys, time
import torch, anchors, material


def sha(f):
    with Path(f).open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def package(source, out, records, weights, arms):
    refs = {}
    files = {}
    expected = 3 * len(arms)
    for seed in range(3):
        for mode in arms:
            f = Path(records) / f"{source}_{seed}_{mode}.json"
            rec = json.loads(f.read_bytes())
            assert (
                rec["seed"] == seed
                and rec["arm"] == mode
                and material.D[int(source)] == rec["source"]
            )
            path = Path(weights) / (rec["state"] + ".pt")
            state = torch.load(path, weights_only=True, map_location="cpu")
            assert anchors.state_hash(state) == rec["state"]
            for file, key in [(f, "fit/" + f.name), (path, "weights/" + path.name)]:
                files[key] = file
                refs[key] = sha(file)
    assert len(files) == 2 * expected
    out = Path(out)
    with zipfile.ZipFile(out, "x", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for name, file in sorted(files.items()):
            z.write(file, name)
        z.writestr("SHA256SUMS", "".join(f"{v}  {k}\n" for k, v in sorted(refs.items())))
    with zipfile.ZipFile(out) as z:
        for name, expected in refs.items():
            with z.open(name) as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == expected
    print(out.name, len(files), out.stat().st_size, sha(out), flush=True)


if __name__ == "__main__":
    package(*sys.argv[1:5], sys.argv[5].split(","))
