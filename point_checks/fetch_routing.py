"""Retrieve the separate routing experiment archives with digest checks."""

import argparse
import csv
from pathlib import Path

from .fetch import ROOT, ThreadPoolExecutor, fetch


def catalog():
    with (ROOT / "validation.csv").open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    with ThreadPoolExecutor(3) as workers:
        list(workers.map(lambda r: fetch(a.root, r, a.check), catalog()))
