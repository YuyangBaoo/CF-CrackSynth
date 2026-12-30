"""Confirm all state and fit records against the separate label diagnostic manifest."""

import hashlib, zipfile, re, json, sys
from pathlib import Path
from collections import Counter


def digest(b):
    return hashlib.sha256(b).hexdigest()


def hfile(f):
    with f.open("rb") as z:
        return hashlib.file_digest(z, "sha256").hexdigest()


def get(p):
    return json.loads(Path(p).read_bytes())


def inventory():
    return {"tut_oracle": get("label_states.json")["states"]}


def validate(path, fitrefs, i):
    table = {k: v for k, v in fitrefs.items() if k.startswith(str(i) + "_")}
    assert len(table) == 24
    wanted = {"fit/" + k + ".json": v["record"] for k, v in table.items()}
    pts = {"weights/" + v["tensor"] + ".pt" for v in table.values()}
    with zipfile.ZipFile(path) as z:
        files = z.namelist()
        assert set(files) == set(wanted) | pts | {"SHA256SUMS"} and len(files) == len(set(files))
        checks = {
            k: v
            for v, k in (l.split("  ") for l in z.read("SHA256SUMS").decode("ascii").splitlines())
        }
        assert set(checks) == set(wanted) | pts
        for f, h in wanted.items():
            data = z.read(f)
            assert digest(data) == h == checks[f]
            assert not re.search(
                r"(/root/|/tmp/|/dev/shm|[Cc]:\\|[Pp]assword|ghp_|github_pat_|@outlook|[eE]-?mail|Desktop|connect\.nmb|127\.0\.0|[Ss][Ss][Hh]\b)",
                data.decode("utf8"),
            ), f
            r = json.loads(data)
            rec = table[Path(f).stem]
            assert (
                r["state"] == rec["tensor"]
                and r["base"] == "real"
                and all(r[k] == rec[k] for k in ["arm", "seed", "source", "view"])
            )
        for f in sorted(pts):
            with z.open(f) as h:
                assert hashlib.file_digest(h, "sha256").hexdigest() == checks[f]
    return hfile(path), len(table)


def main(tiers, root=Path("shelves")):
    keys = inventory()
    entries = {}
    N = 0
    for tier in tiers:
        for i in range(5):
            name = tier + "_" + str(i) + ".zip"
            h, n = validate(root / name, keys[tier], i)
            N += n
            entries[name] = h
            print(name, h, n, flush=True)
    data = "".join(h + "  " + f + "\n" for f, h in sorted(entries.items()))
    out = root / ("SHA256-" + "-".join(tiers) + ".txt")
    if out.exists():
        assert out.read_bytes() == data.encode()
    else:
        out.write_bytes(data.encode())
    print("Verified", N, "model and fit entries. ", hfile(out))


if __name__ == "__main__":
    main(sys.argv[1:] or ["tut_oracle"])
