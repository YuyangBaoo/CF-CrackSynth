"""Compact public receipt. Numerical scores are not needed for any of these checks."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from .files import file_sha, read, save, verify
from .route_inputs import ORDER
from .route_predict import blocks, headers


def build(frames, queries, out, ledger):
    out.mkdir(exist_ok=True, parents=True)
    receipt = {}
    rows = []
    matches = []
    for panel in ORDER:
        f = frames / panel / "index.json"
        verify(f, read(frames / "photo_seal.json")[panel])
        verify(queries / panel / "index.json", file_sha(f))
        data = read(f)
        info = headers(frames, queries, panel)
        assert info["sites"]["count"] == 128 * len(data["rows"])
        assert info["sites"]["index"] == file_sha(f)
        receipt[panel] = dict(
            info,
            photos=len(data["rows"]),
            lots=len(set(r["lot"] for r in data["rows"])),
            excluded=dict(Counter(r["reason"] for r in data["excluded"])),
        )
        if ledger:
            manifest = read(ledger / "seal.json")
            bound = {}
            for tag, sl in blocks(data["rows"]):
                key = panel + "/" + tag
                path = ledger / (key + ".json")
                verify(path, manifest[key])
                assert read(path)["protocol"] == dict(info, start=sl.start, stop=sl.stop)
                bound[key] = manifest[key]
            receipt[panel]["maps_and_estimates"] = bound
        for r in data["rows"]:
            rows.append(
                [
                    panel,
                    r["uid"],
                    r["grid"],
                    r["source"],
                    r["lot"],
                    r["w"],
                    r["h"],
                    r.get("orientation", 1),
                ]
            )
        for r in data["excluded"]:
            matches.append([panel, r["uid"], r["reason"], r.get("match"), r.get("similarity")])
    for name, head, content in [
        ("routing_images", "panel uid grid subset lot width height exif_orientation", rows),
        ("routing_exclusions", "panel uid reason match cosine", matches),
    ]:
        with (out / (name + ".csv")).open("w", encoding="utf8", newline="") as stream:
            w = csv.writer(stream, lineterminator="\n")
            w.writerow(head.split())
            w.writerows(content)
    name = "routing_predictions" if ledger else "routing_inputs"
    save(out / (name + ".json"), receipt)
    print(
        len(rows),
        len(matches),
        sum(v["sites"]["count"] for v in receipt.values()),
        name,
        file_sha(out / (name + ".json")),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("frames", "queries", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--ledger", type=Path)
    a = p.parse_args()
    build(a.frames, a.queries, a.out, a.ledger)
