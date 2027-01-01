"""Run all CPU checks on the released counts in an independent temporary folder."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from replay import HERE, check


def visit(node, trail):
    for key in trail:
        node = node[key]
    return node


def verify(dest):
    check()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for name in [
        "replay",
        "equal_lists",
        "matched_regions",
        "queue_scores",
        "audit_replay",
        "operating",
    ]:
        cmd = [sys.executable, "-B", str(HERE / (name + ".py"))]
        if name != "operating":
            cmd.extend(["--out", str(dest)])
        r = subprocess.run(cmd, env=env, cwd=HERE, stdout=subprocess.PIPE, text=True, check=True)
        if name == "replay":
            print(r.stdout.strip(), flush=True)
        else:
            print(name, "completed", flush=True)
    total = 0
    for file, items in json.loads((HERE / "checks.json").read_bytes()).items():
        scores = json.loads((dest / file).read_bytes())
        for case in items:
            got = visit(scores, case["key"])
            ref = case["expected"]
            if isinstance(ref, list):
                assert isinstance(got, list) and len(ref) == len(got)
                values = list(zip(got, ref, strict=True))
            else:
                values = [(got, ref)]
            for actual, target in values:
                if not math.isclose(actual, target, rel_tol=1e-11, abs_tol=1e-8):
                    raise ValueError((file, case["key"], actual, target))
                total += 1
    print("Matched", total, "recorded values.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=Path,
        help="Optional empty output directory for keeping the numerical results.",
    )
    args = parser.parse_args()
    if args.out is None:
        with TemporaryDirectory(prefix="paired_replay_") as tmp:
            verify(Path(tmp).resolve())
    else:
        folder = args.out.resolve()
        if folder.exists() and any(folder.iterdir()):
            raise ValueError("Choose an empty output directory.")
        folder.mkdir(parents=True, exist_ok=True)
        verify(folder)
