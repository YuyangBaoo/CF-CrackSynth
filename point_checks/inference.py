"""Sealed predictions from photos, fixed weights and sparse lists only.

This driver has no argument for a provider dataset. Compressed working maps
may live in an independent scratch directory. The block digests refer to the
uncompressed scores so that they can be checked independently of compression.
"""

import argparse
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import zstandard

from . import checks, convolution, detectors, fit, inventory, priors
from . import prediction as pred
from .audit import quantize
from .design import (
    ABLATIONS,
    BATCH,
    COMPETITORS,
    DATASETS,
    FRACTIONS,
    PRIMARY,
    SEEDS,
    noise,
)
from .files import Maps, canon, digest, file_sha, read, save, seq, verify
from .network import GRID, signs

CHUNK = 8 * BATCH


def jobs(panel):
    for tag, key, plan in checks.plans(panel):
        if key == "prior":
            for s in SEEDS:
                yield tag, s, "sampling" if plan.secondary() else "main"
            if plan.full():
                if panel in PRIMARY:
                    for s in SEEDS:
                        yield tag, s, "controls"
                yield tag, 0, "sam"
        else:
            yield tag, int(key[-1]), "alternate"


def stem(tag, seed, role):
    return f"{tag}-s{seed}-{role}"


def partkey(start):
    return "%05d" % start


def expected(panel, tag, role):
    if role == "main":
        methods = ["shared", *FRACTIONS, *COMPETITORS]
        if tag == "both-128-0" and panel in PRIMARY:
            methods.append("flipped")
    elif role == "sampling":
        methods = ["shared"]
    elif role == "controls":
        methods = list(ABLATIONS)
    elif role == "alternate":
        methods = ["alternate"]
    elif role == "sam":
        methods = ["guided", "points"]
    else:
        raise KeyError(role)
    return methods


def simple(net, f, reads):
    return pred.stored(pred.map_logits(net, f, reads)["shared"].reshape(-1, GRID, GRID))


class Models:
    def __init__(self, args):
        self.path = args.fitted
        self.device = args.device
        self.sam_path = args.sam
        self.nets = {}
        self.sam_model = None
        for line in Path(__file__).with_name("weights.sha256").read_text().splitlines():
            h, file = line.split()
            verify(self.path / Path(file).name, h)

    def get(self, key, s):
        if (key, s) not in self.nets:
            if key in COMPETITORS:
                m = convolution.restore(self.path, s, self.device, key)
            else:
                m = fit.restore(self.path, key, s, self.device)
            self.nets[(key, s)] = m
        return self.nets[(key, s)]

    def sam(self):
        if self.sam_model is None:
            self.sam_model = detectors.sam(self.sam_path, self.device)
        return self.sam_model


class Study:
    def __init__(self, panel, args):
        self.panel = panel
        self.root = args.surveys / panel
        self.rows, self.rgb = inventory.load(self.root)
        self.z = {}
        self.modes = {tag: (key, p) for tag, key, p in checks.plans(panel)}

    def prior(self, key):
        if key not in self.z:
            self.z[key] = priors.get(self.root, key)
        return self.z[key]


@torch.inference_mode()
def predict(cohort, models, task, start, end, locations, replies):
    tag, s, role = task
    key, plan = cohort.modes[tag]
    panel = cohort.panel
    output = defaultdict(list)
    records = []
    needed = expected(panel, tag, role)
    for k in range(start, end, BATCH):
        v = slice(k, min(k + BATCH, end))
        rgb = np.array(cohort.rgb[v])
        z = np.array(cohort.prior(key)[v])
        loc, labels = locations[v], replies[v]
        first = z.astype("float32").mean(1)
        if role == "sam":
            responses = detectors.prompts(
                models.sam(), rgb, [a.cell for a in loc], labels, first
            )
            maps = {name: quantize(a) for name, a in responses.items()}
        else:
            features = pred.prepare_features(rgb, z, models.device)
            data = pred.pack(loc, labels, models.device)
            if role == "main":
                more = {}
                if "flipped" in needed:
                    damaged = [
                        noise(plan, panel, r["uid"], a) for r, a in zip(cohort.rows[v], labels)
                    ]
                    more["flipped"] = signs(pred.pack(loc, damaged, models.device).y)
                net = models.get("learned", s)
                maps, items = pred.survey(
                    net, features, quantize(first), loc, labels, FRACTIONS, extras=more
                )
                records.extend(items)
                hints = np.stack(
                    [
                        convolution.hints(site.cell, observed)
                        for site, observed in zip(loc, labels)
                    ]
                )
                d = torch.as_tensor(hints, device=features.device).float() / 4.0
                for name in COMPETITORS:
                    maps[name] = pred.stored(models.get(name, s)(features, d))
            elif role == "controls":
                maps = {name: simple(models.get(name, s), features, data) for name in ABLATIONS}
            else:
                name = "alternate" if role == "alternate" else "shared"
                maps = {name: simple(models.get("learned", s), features, data)}
        assert set(maps) == set(needed)
        for name, a in maps.items():
            if a.shape != (len(labels), GRID, GRID):
                raise ValueError((name, a.shape))
            output[name].append(a)
    return {name: np.concatenate(a) for name, a in output.items()}, records


def persist(path, log, slug, maps, records):
    out = Maps(path / slug)
    for key, values in maps.items():
        out.store(key, values)
    data = dict(seals=out.seals)
    if records:
        assert len(records) == len(next(iter(maps.values())))
        raw = canon(records)
        data.update(audit=digest(raw))
        target = log / (slug + ".audit.zst")
        target.write_bytes(zstandard.ZstdCompressor(level=5).compress(raw))
    save(log / (slug + ".json"), data)
    return data


def check_tasks(cohort, task):
    return task in set(jobs(cohort.panel))


def run(cohort, models, args, task):
    if not check_tasks(cohort, task):
        raise ValueError(task)
    tag, s, role = task
    key, plan = cohort.modes[tag]
    label = stem(*task)
    path = args.maps / cohort.panel / label
    log = args.output / cohort.panel / label
    log.mkdir(parents=True, exist_ok=True)
    root = cohort.root
    sites = checks.index(root, "sites")[tag]
    answers = checks.index(root, "answers")[tag]
    head = read(root / (key + ".json"))
    if head["values"] != sites["prior"]:
        raise IOError("Detector and design differ")
    descriptor = dict(
        panel=cohort.panel,
        tag=tag,
        role=role,
        seed=s,
        sites=sites["sha"],
        replies=answers["sha"],
        index=sites["index"],
        prior=sites["prior"],
    )
    header = log / "job.json"
    if header.exists() and read(header) != descriptor:
        raise IOError("Inputs changed. Use a fresh output directory.")
    if not header.exists():
        save(header, descriptor)
    n = len(cohort.rows)
    locations, replies = checks.get(root, tag, cohort.rows)
    tic = time.monotonic()
    pending = None
    blocks = {}
    with ThreadPoolExecutor(max_workers=1) as writer:
        for chunk in seq(n, CHUNK):
            slug = partkey(chunk.start)
            seal = log / (slug + ".json")
            if seal.exists():
                if not (path / slug).exists():
                    raise IOError("A sealed block is absent. Rebuild to a new directory.")
                assert set(read(seal)["seals"]) == set(expected(cohort.panel, tag, role))
                continue
            maps, records = predict(
                cohort, models, task, chunk.start, chunk.stop, locations, replies
            )
            if pending is not None:
                pending.result()
            pending = writer.submit(persist, path, log, slug, maps, records)
            if chunk.start == 0 or chunk.stop % 480 == 0:
                print(
                    cohort.panel,
                    label,
                    chunk.stop,
                    "/",
                    n,
                    round(time.monotonic() - tic, 1),
                    flush=True,
                )
        if pending is not None:
            pending.result()
    for chunk in seq(n, CHUNK):
        slug = partkey(chunk.start)
        blocks[slug] = file_sha(log / (slug + ".json"))
    seal = dict(task=descriptor, n=n, blocks=blocks)
    dest = log / "complete.json"
    if dest.exists() and read(dest) != seal:
        raise IOError("Results changed")
    save(dest, seal)
    print(
        "SEALED",
        cohort.panel,
        label,
        n,
        file_sha(dest)[:16],
        round(time.monotonic() - tic, 1),
        flush=True,
    )


def seal(args):
    table = {}
    for k in args.panels:
        n = len(read(args.surveys / k / "index.json")["rows"])
        answers = checks.index(args.surveys / k, "answers")
        for task in jobs(k):
            tag, _, role = task
            job = stem(*task)
            log = args.output / k / job
            complete = read(log / "complete.json")
            assert complete["task"] == read(log / "job.json")
            assert complete["n"] == n and complete["task"]["replies"] == answers[tag]["sha"]
            blocks = complete["blocks"]
            assert set(blocks) == {partkey(c.start) for c in seq(n, CHUNK)}
            for chunk in seq(n, CHUNK):
                key = partkey(chunk.start)
                fields = log / (key + ".json")
                verify(fields, blocks[key])
                item = read(fields)
                assert ("audit" in item) == (role == "main")
                assert set(item["seals"]) == set(expected(k, tag, role))
                for name, (count, h) in item["seals"].items():
                    assert count == chunk.stop - chunk.start and len(h) == 64
                    assert (args.maps / k / job / key / (name + ".zst")).is_file()
            table[k + "/" + job] = file_sha(log / "complete.json")
    save(args.output / "map_seal.json", table)
    print("Sealed", len(table), "jobs", file_sha(args.output / "map_seal.json"), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("surveys", type=Path)
    p.add_argument("maps", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--panels", nargs="+", default=DATASETS)
    p.add_argument("--roles", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--tags", nargs="+")
    p.add_argument("--fitted", type=Path)
    p.add_argument("--sam", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    if a.seal:
        seal(a)
        return
    fit.setup(0)
    nets = Models(a)
    for k in a.panels:
        survey = Study(k, a)
        for task in jobs(k):
            tag, s, kind = task
            if a.roles and kind not in a.roles:
                continue
            if a.seeds and s not in a.seeds:
                continue
            if a.tags and tag not in a.tags:
                continue
            run(survey, nets, a, task)
        del survey


if __name__ == "__main__":
    main()
