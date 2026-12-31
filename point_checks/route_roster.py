"""Reconstruct the published roster from the three provider archives alone.

The full earlier-image search is a separate step in REBUILD.md. Here all
exclusions must be verified against an earlier image of the same survey.
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from .files import read, verify
from .inventory import CUTOFF
from .route_inputs import ORDER, screen

DOC = Path(__file__).resolve().parent / "seals"


class Roster:
    def __init__(self):
        with (DOC / "routing_exclusions.csv").open(encoding="utf8", newline="") as f:
            self.exclusions = {row["uid"]: row for row in csv.DictReader(f)}
        assert len(self.exclusions) == 211
        self.visited = set()

    def accept(self, rows, sm):
        seen = {}
        take = []
        for i, v in enumerate(rows):
            uid = v["uid"]
            name = v["panel"] + "/" + uid
            assert name not in seen
            if uid not in self.exclusions:
                seen[name] = i
                take.append(i)
                continue
            rule = self.exclusions[uid]
            other = rule["match"]
            assert rule["panel"] == v["panel"] and rule["reason"] == "near" and other in seen
            # Independently evaluate the eight orientations of this one match.
            u = sm[i].reshape(24, 24)
            t = sm[seen[other]].reshape(24, 24)
            value = max(
                float((np.rot90(z, j) * t).sum(dtype=np.float64))
                for z in (u, u[::-1])
                for j in range(4)
            )
            saved = float(rule["cosine"])
            assert value > CUTOFF and saved > CUTOFF and abs(value - saved) < 3e-6
            v.update(reason="near", match=other, similarity=saved)
            self.visited.add(uid)
        return take


def run(cache, out):
    roster = Roster()
    screen(cache, out, None, None, index=roster)
    assert roster.visited == set(roster.exclusions)
    lock = read(DOC / "routing_inputs.json")
    for k in ORDER:
        verify(out / k / "index.json", lock[k]["sites"]["index"])
    print("Validated all three rosters from provider files and the original selection.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    run(args.cache, args.out)
