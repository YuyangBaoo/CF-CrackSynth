"""Check release digests and unpack a local numerical workspace, using only Python 3.11+."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, re, shutil, stat, zipfile

HERE = Path(__file__).resolve().parent

def read_manifest(file):
    result = {}
    for line in file.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        if not re.fullmatch(r"[a-f0-9]{64}  \d{2}_[A-Za-z_0-9]+\.zip", line):
            raise ValueError(f"Invalid line in {file.name}")
        key, name = line.split("  ", 1)
        if name in result:
            raise ValueError(f"Repeated file name {name}")
        result[name] = key
    if not result:
        raise ValueError("The digest list is empty")
    return result

def verify(path, expected):
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected:
            raise ValueError(f"Incorrect SHA-256 for {path.name}")
    print("Verified", path.name, flush=True)

def entries(archive, name, root, used):
    prefix = {"16":"records", "25":"diagnostics", "26":"example_models", "27":"diagnostics"}[name[:2]]
    for info in archive.infolist():
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts or "\\" in info.filename or ":" in info.filename:
            raise ValueError(f"Unexpected archive path in {name}")
        if info.is_dir():
            continue
        if stat.S_ISLNK(info.external_attr >> 16):
            raise ValueError("Symbolic link in archive")
        if prefix == "records":
            path = PurePosixPath(prefix) / path
        if path.parts[0] != prefix:
            raise ValueError(f"Missing {prefix} prefix in {name}")
        dest = root.joinpath(*path.parts)
        identity = path.as_posix().casefold()
        if not dest.resolve().is_relative_to(root) or identity in used:
            raise ValueError(f"Conflicting path in {name}")
        used.add(identity)
        yield info, dest

def unpack(directory, out, models, manifest):
    wanted = {"16", "25", "27"}
    if models:
        wanted.add("26")
    names = sorted(x for x in manifest if x[:2] in wanted)
    if len(names) != len(wanted) or {n[:2] for n in names} != wanted:
        raise ValueError("Missing archive in SHA256SUMS")
    if out.exists():
        raise FileExistsError("Choose a new output directory")
    for n in names:
        verify(directory / n, manifest[n])
    used = set()
    out.mkdir(parents=True, exist_ok=False)
    for n in names:
        count = 0
        with zipfile.ZipFile(directory / n) as archive:
            for info, path in entries(archive, n, out, used):
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst, 1 << 20)
                count += 1
        print("Extracted", n, count, "files", flush=True)
    for part in ["records/panelcache/ready.json", "diagnostics/rep/data/cases.json",
                 "diagnostics/verify_results.py", "diagnostics/SHA256SUMS"]:
        if not (out / part).is_file():
            raise FileNotFoundError(part)
    if models and not (out / "example_models/models.json").is_file():
        raise FileNotFoundError("Missing example models")
    print("In the new output directory, run")
    print("  python -B diagnostics/verify_results.py records")
    if models:
        print("  python -B diagnostics/rep/example_models.py check example_models --records records")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Local release download directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="New directory for archives 16, 25 and 27")
    group.add_argument("--verify", action="store_true", help="Check all known local ZIP files without extracting")
    group.add_argument("--all", action="store_true", help="Require and verify every release ZIP file without extracting")
    parser.add_argument("--models", action="store_true", help="With --out, also extract the fitted examples in 26")
    args = parser.parse_args()
    manifest = read_manifest(HERE / "SHA256SUMS")
    if args.out:
        unpack(args.directory, args.out.resolve(), args.models, manifest)
    else:
        if args.models:
            parser.error("--models requires --out")
        paths = [args.directory / n for n in manifest if args.all or (args.directory / n).is_file()]
        if not paths:
            raise FileNotFoundError("No matching release files found")
        for path in paths:
            verify(path, manifest[path.name])
        print("Matched", len(paths), "of", len(manifest), "listed archives")

if __name__ == "__main__":
    main()
