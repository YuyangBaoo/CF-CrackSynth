"""Obtain public provider archives by digest. Run after reading provider terms.

Nothing in this utility extracts an archive. A pre-downloaded file of the
expected name and digest is also accepted. Use a private working directory.
"""

import argparse
import csv
import hashlib
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def catalog():
    with (ROOT / "inputs.csv").open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def checked(path, r):
    if path.stat().st_size != int(r["bytes"]):
        raise ValueError("Length mismatch " + str(path))
    algo, digest = r["checksum"].split(":")
    with path.open("rb") as f:
        if hashlib.file_digest(f, algo).hexdigest() != digest:
            raise ValueError("Checksum mismatch " + str(path))
    with path.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    print(r["panel"], path.name, sha, flush=True)
    return sha


def fetch(root, r, check=False):
    path = root / r["panel"] / r["file"]
    if path.exists() or check:
        return checked(path, r)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.part")
    urls = [r["url"]]
    if "zenodo.org/" in r["url"]:
        urls.append(r["url"].replace("/records/", "/api/records/").split("?")[0] + "/content")
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                urls[attempt % len(urls)],
                headers={"User-Agent": "PointChecks/1.0 (research data reproduction)"},
            )
            with urllib.request.urlopen(req, timeout=120) as source, temp.open("wb") as out:
                while chunk := source.read(1 << 20):
                    out.write(chunk)
                    if out.tell() > int(r["bytes"]):
                        raise ValueError("Archive larger than record")
            sha = checked(temp, r)
            temp.replace(path)
            return sha
        except (OSError, ValueError) as e:
            temp.unlink(missing_ok=True)
            if attempt >= 3:
                raise
            print("Retry", path.name, attempt, type(e).__name__, flush=True)
            time.sleep(4 * (attempt + 1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--panels", nargs="+")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    jobs = [r for r in catalog() if not a.panels or r["panel"] in a.panels]
    if not jobs:
        raise ValueError("No matching archives")
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(lambda r: fetch(a.root, r, a.check), jobs))
