"""Portable storage for sealed outputs. Each block covers consecutive photographs."""

import json
from hashlib import sha256
from pathlib import Path

import numpy as np


def digest(data):
    return sha256(data).hexdigest()


def file_sha(path):
    import hashlib

    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canon(obj):
    return (
        json.dumps(
            obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False
        )
        + "\n"
    ).encode("utf8")


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    tmp.write_bytes(canon(obj))
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_bytes())


def verify(path, h):
    if file_sha(path) != h:
        raise ValueError("Checksum mismatch " + str(path))


def seq(n, count):
    for start in range(0, n, count):
        yield slice(start, min(start + count, n))


def array_digest(a):
    return digest(memoryview(np.ascontiguousarray(a)).cast("B"))


def encode(a):
    """Store 256-square int16 logit codes with lossless modular first differences."""
    import zstandard as zstd

    assert a.dtype == np.int16 and a.shape[1:] == (256, 256)
    delta = a.astype("<i2", copy=True)
    delta[:, :, 1:] -= delta[:, :, :-1]
    delta[:, 1:, 0] -= delta[:, :-1, 0]
    bits = delta.view("<u2")
    bits[:] = (bits << 1) ^ (delta >> 15).astype("<u2")
    return zstd.ZstdCompressor(level=2).compress(bits.view("u1").reshape(-1, 2).T.copy())


def decode(buf, count):
    import zstandard as zstd

    raw = zstd.ZstdDecompressor().decompress(buf, max_output_size=count * 131072)
    b = (
        np.frombuffer(raw, "u1")
        .reshape(2, count * 65536)
        .T.copy()
        .view("<u2")
        .reshape(count, 256, 256)
    )
    d = ((b >> 1) ^ (-(b & 1))).view("<i2")
    d[:, :, 0] = np.cumsum(d[:, :, 0], axis=1, dtype=np.int16)
    return np.cumsum(d, axis=2, dtype=np.int16)


class Maps:
    def __init__(self, folder):
        self.path = Path(folder)
        self.path.mkdir(parents=True, exist_ok=True)
        self.seals = {}

    def store(self, name, z):
        if name in self.seals:
            raise FileExistsError(name)
        h = array_digest(z)
        raw = encode(z)
        if h != array_digest(decode(raw, len(z))):
            raise IOError("Lossy logit storage")
        p = self.path / (name + ".zst")
        p.write_bytes(raw)
        self.seals[name] = [len(z), h]

    def fetch(self, name):
        n, h = self.seals[name]
        v = decode((self.path / (name + ".zst")).read_bytes(), n)
        if array_digest(v) != h:
            raise IOError("Map checksum error for " + name)
        return v
