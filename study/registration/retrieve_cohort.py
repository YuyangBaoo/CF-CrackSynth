"""Public archives only. A lock digest is required. Verify size and the provider checksum.
Example after registration: python retrieve_cohort.py <lock digest> bridge --workers 4
No assembly or evaluation is performed in this process.
"""

import sys, datetime as dt, hashlib, os, json, time, argparse
import urllib.request as url, urllib.error
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed


def sha(p, typ="sha256"):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, typ).hexdigest()


def when():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def check(p, r):
    typ = "md5" if "md5" in r else "sha256"
    return p.exists() and p.stat().st_size == r["bytes"] and sha(p, typ) == r[typ]


def pull(r, folder, ntry):
    name = r["name"]
    assert Path(name).name == name and not name.startswith(".")
    full = folder / name
    if check(full, r):
        return "existing", name, 0
    if full.exists():
        return "error", name, "invalid existing file"
    part = folder / (name + ".part")
    begin = when()
    for attempt in range(ntry):
        uri = r["urls"][attempt % len(r["urls"])]
        valid = uri.startswith(
            ("https://zenodo.org/", "https://huggingface.co/datasets/Voxel51/dacl10k/")
        )
        if not valid:
            raise ValueError("Non-provider link")
        offset = part.stat().st_size if part.exists() else 0
        if offset == r["bytes"] and check(part, r):
            part.rename(full)
            return "revalidated", name, r["bytes"]
        if offset >= r["bytes"]:
            offset = 0
        headers = {"User-Agent": "CF-CrackSynth/2 (academic reproducibility)"}
        if offset > 0:
            headers["Range"] = f"bytes={offset}-"
        try:
            with url.urlopen(url.Request(uri, headers=headers), timeout=100) as f:
                if f.status == 206:
                    if not f.headers.get("Content-Range", "").startswith(
                        "bytes " + str(offset) + "-"
                    ):
                        raise ValueError("unexpected byte range")
                elif f.status == 200:
                    offset = 0
                else:
                    raise ValueError(f.status)
                if (
                    f.headers.get("Content-Length")
                    and int(f.headers["Content-Length"]) + offset != r["bytes"]
                ):
                    raise ValueError("size header")
                with open(part, "ab" if offset else "wb") as g:
                    while True:
                        block = f.read(1024 * 512)
                        if not block:
                            break
                        g.write(block)
                        if g.tell() > r["bytes"]:
                            raise ValueError("size overflow")
            if not check(part, r):
                raise ValueError("size or checksum mismatch")
            part.rename(full)
            return (
                "ok",
                name,
                dict(
                    start=begin, end=when(), bytes=r["bytes"], sha256=sha(full), attempt=attempt + 1
                ),
            )
        except Exception as e:
            error = type(e).__name__ + " " + str(getattr(e, "code", str(e)[:70]))
            if attempt + 1 < ntry:
                delay = 90 if getattr(e, "code", 0) == 429 else min(24, 2**attempt)
                time.sleep(delay)
    return "error", name, error


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("digest")
    ap.add_argument("collection")
    ap.add_argument("--local", default="inputs")
    ap.add_argument("--plan", default="lock.json")
    ap.add_argument("--manifest", default="cohort.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--retries", type=int, default=5)
    args = ap.parse_args()
    if sha(args.plan) != args.digest:
        raise ValueError("Check public registration first")
    lock = json.loads(Path(args.plan).read_bytes())
    if sha(args.manifest) != lock["cohort_sha256"]:
        raise ValueError("Wrong file inventory")
    rows = [
        r
        for r in json.loads(Path(args.manifest).read_bytes())
        if r["collection"] == args.collection
    ]
    if not rows:
        raise ValueError(args.collection)
    folder = Path(args.local) / args.collection
    folder.mkdir(exist_ok=True, parents=True)
    print(when(), args.collection, len(rows), args.digest, flush=True)
    errors = 0
    done = 0
    with (
        open(folder / "receipt.jsonl", "a", encoding="utf8") as handle,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
    ):
        jobs = [pool.submit(pull, r, folder, args.retries) for r in rows]
        for x in as_completed(jobs):
            rec = x.result()
            done += 1
            print(json.dumps([when(), *rec]), file=handle, flush=True)
            if rec[0] == "error":
                print(*rec, flush=True)
                errors += 1
            if done <= 2 or done % 40 == 0:
                print(when(), done, "/", len(rows), "errors", errors, flush=True)
    print(when(), "verified", done - errors, "failures", errors, flush=True)
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
