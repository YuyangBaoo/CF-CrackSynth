"""Create and verify a compact, image-free receipt of all prediction jobs.

Publication of the receipt precedes comparison of maps with the full
reference masks. No members of the provider archives are needed for --check.
"""

import argparse
import hashlib
import json
from pathlib import Path

N = dict(
    ledger=168,
    extra_ledger=40,
    aux_ledger=52,
    quota_ledger=24,
    decoder_ledger=18,
    decoder_extra_ledger=3,
)


def canon(x):
    return (
        json.dumps(
            x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        + "\n"
    ).encode()


def sha(x):
    return hashlib.sha256(x).hexdigest()


def load_job(root, key, expected):
    path = root / key
    screen = key.endswith("/screen")
    data = (path.with_suffix(".json") if screen else path / "complete.json").read_bytes()
    if sha(data) != expected:
        raise ValueError(key)
    obj = json.loads(data)
    if canon(obj) != data:
        raise ValueError("Unexpected serialization")
    if not screen:
        for k, v in obj["blocks"].items():
            if sha((path / (k + ".json")).read_bytes()) != v:
                raise ValueError((key, k))
    return obj


def verify(payload):
    if set(payload) != set(N):
        raise ValueError("Incomplete application list")
    for part, expected_n in N.items():
        a = payload[part]
        jobs = a["jobs"]
        if len(jobs) != expected_n:
            raise ValueError((part, len(jobs), expected_n))
        expected = {k: sha(canon(j)) for k, j in jobs.items()}
        if sha(canon(expected)) != a["sha256"]:
            raise ValueError(part)
        blocks = sum(len(j.get("blocks", ())) for j in jobs.values())
        print(part, len(jobs), "entries", blocks, "blocks", a["sha256"])


def build(work, out):
    payload = {}
    for part in N:
        root = work / part
        seal = (root / "map_seal.json").read_bytes()
        jobs = {k: load_job(root, k, h) for k, h in json.loads(seal).items()}
        payload[part] = dict(sha256=sha(seal), jobs=jobs)
    verify(payload)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "predictions.json"
    f.write_bytes(canon(payload))
    print(sha(f.read_bytes()), f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path, nargs="?")
    p.add_argument("output", type=Path, nargs="?")
    p.add_argument("--check", type=Path)
    a = p.parse_args()
    if a.check:
        verify(json.loads(a.check.read_bytes()))
    elif a.work and a.output:
        build(a.work, a.output)
    else:
        p.error("Specify work and output folders, or --check FILE")
