"""Mask-free computation of the additional diagnostics specified in ADDITIONAL.md."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from . import checks, normalization, priors
from . import inference as run
from . import prediction as pred
from .design import BATCH, PRIMARY, SEEDS
from .eight import SMALL
from .files import array_digest, file_sha, read, save, seq, verify
from .fit import setup

NORMAL = ("fixed64", "unit")
FIRST = "both-128-0"


@torch.inference_mode()
def eligible(net, rgb, device):
    im = (
        torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    )
    p = net(im).sigmoid()
    for dims in [(2,), (3,), (2, 3)]:
        p = torch.maximum(p, net(im.flip(dims)).sigmoid().flip(dims))
    p = F.interpolate(p.cpu(), size=(512, 512), mode="bilinear", align_corners=False)[
        :, 0
    ].numpy()
    mask = np.stack(
        [(v <= 0.05) & ~ndimage.binary_dilation(v >= 0.10, iterations=5) for v in p]
    )
    return mask.reshape(len(rgb), 256, 2, 256, 2).all((2, 4))


def screen(args, cohort, nets):
    root = args.output / cohort.panel
    root.mkdir(exist_ok=True, parents=True)
    dest = root / "screen.npz"
    data = np.empty((len(cohort.rows), 5, 8192), dtype=np.uint8)
    for v in seq(len(cohort.rows), 8):
        rgb = np.array(cohort.rgb[v])
        for j, net in enumerate(nets):
            ok = eligible(net, rgb, args.device)
            data[v, j] = np.packbits(ok.reshape(len(rgb), -1), axis=1)
    np.savez_compressed(dest, bits=data)
    result = dict(
        sha=file_sha(dest), bits=array_digest(data), index=file_sha(cohort.root / "index.json")
    )
    save(root / "screen.json", result)
    print("SCREEN", cohort.panel, len(data), result["sha"][:20], flush=True)


@torch.inference_mode()
def normalized(cohort, models, task, start, end, locations, replies):
    _, s, _ = task
    values = {key: [] for key in NORMAL}
    for k in range(start, end, BATCH):
        v = slice(k, min(k + BATCH, end))
        rgb = np.array(cohort.rgb[v])
        z = np.array(cohort.prior("prior")[v])
        f = pred.prepare_features(rgb, z, models.device)
        observed = pred.pack(locations[v], replies[v], models.device)
        for key in NORMAL:
            values[key].append(run.simple(models.get(key, s), f, observed))
    return {k: np.concatenate(v) for k, v in values.items()}, []


def tasks():
    for seed in SEEDS:
        yield FIRST, seed, "normalized"
        for p in SMALL:
            yield p.tag(), seed, "eight"


def execute(args, cohort, models, task):
    tag, s, role = task
    is_small = role == "eight"
    area = args.small / cohort.panel if is_small else cohort.root
    assert file_sha(area / "index.json") == file_sha(cohort.root / "index.json")
    name = run.stem(*task)
    folder = args.output / cohort.panel / name
    folder.mkdir(exist_ok=True, parents=True)
    path = args.maps / cohort.panel / name
    locations, labels = checks.get(area, tag, cohort.rows)
    head = read(cohort.root / "prior.json")
    sites = checks.index(area, "sites")[tag]
    answers = checks.index(area, "answers")[tag]
    assert head["values"] == sites["prior"]
    desc = dict(
        panel=cohort.panel,
        tag=tag,
        role=role,
        seed=s,
        sites=sites["sha"],
        replies=answers["sha"],
        index=sites["index"],
        prior=sites["prior"],
    )
    header = folder / "job.json"
    if header.exists():
        assert read(header) == desc
    else:
        save(header, desc)
    tic = time.monotonic()
    plan = (tag, s, "main" if is_small else role)
    blocks = {}
    n = len(cohort.rows)
    for v in seq(n, run.CHUNK):
        slug = run.partkey(v.start)
        p = folder / (slug + ".json")
        if not p.exists():
            fn = run.predict if is_small else normalized
            maps, records = fn(cohort, models, plan, v.start, v.stop, locations, labels)
            run.persist(path, folder, slug, maps, records)
        seal = read(p)
        assert set(seal["seals"]) == set(
            run.expected(cohort.panel, tag, "main") if is_small else NORMAL
        )
        assert ("audit" in seal) == is_small
        blocks[slug] = file_sha(p)
        if v.start == 0:
            print(
                cohort.panel, name, "first block", round(time.monotonic() - tic, 1), flush=True
            )
    save(folder / "complete.json", dict(task=desc, n=n, blocks=blocks))
    print("SEALED", cohort.panel, name, n, round(time.monotonic() - tic, 1), flush=True)


def seal(args):
    checksums = {}
    for panel in args.panels:
        folder = args.output / panel
        p = folder / "screen.json"
        verify(folder / "screen.npz", read(p)["sha"])
        checksums[panel + "/screen"] = file_sha(p)
        for task in tasks():
            name = run.stem(*task)
            log = folder / name
            p = log / "complete.json"
            info = read(p)
            assert info["task"] == read(log / "job.json")
            for part, h in info["blocks"].items():
                b = log / (part + ".json")
                verify(b, h)
                for field in read(b)["seals"]:
                    assert (args.maps / panel / name / part / (field + ".zst")).is_file()
            checksums[panel + "/" + name] = file_sha(p)
    save(args.output / "map_seal.json", checksums)
    print("Sealed", len(checksums), file_sha(args.output / "map_seal.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["surveys", "small", "maps", "output"]:
        p.add_argument(k, type=Path)
    for k in ["fitted", "contrast", "anchors"]:
        p.add_argument("--" + k, type=Path)
    p.add_argument("--panels", nargs="+", default=PRIMARY)
    p.add_argument(
        "--roles",
        nargs="+",
        choices=["eight", "normalized", "screen"],
        default=["eight", "normalized", "screen"],
    )
    p.add_argument("--device", default="cuda")
    p.add_argument("--seal", action="store_true")
    p.set_defaults(sam=None)
    a = p.parse_args()
    if a.seal:
        seal(a)
    else:
        setup(0)
        models = run.Models(a)
        if "normalized" in a.roles:
            for key in NORMAL:
                for s in SEEDS:
                    models.nets[key, s] = normalization.restore(a.contrast, key, s, a.device)
        if "screen" in a.roles:
            nets = priors.restore(a.anchors, 0, a.device)
        for panel in a.panels:
            survey = run.Study(panel, a)
            survey.modes.update({p.tag(): ("prior", p) for p in SMALL})
            if "screen" in a.roles:
                screen(a, survey, nets)
            for task in tasks():
                if task[2] in a.roles:
                    execute(a, survey, models, task)
            del survey
