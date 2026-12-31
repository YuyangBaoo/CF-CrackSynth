"""Fixed-count secondary survey. Work only with sparse replies until maps are sealed."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from . import checks, convolution, fixed_count
from . import inference as run
from .audit import quantize
from .design import BATCH, PRIMARY, SEEDS
from .files import array_digest, file_sha, read, save, seq, verify
from .fit import setup
from .prediction import prepare_features
from .proposal import areas

SIZES = (32, 128)
ARMS = ("stratum", "twofold", "unrestricted", "profile_unet")


def tag(k):
    return f"count-{k}-0"


def paths(surveys, quota, panel, k):
    source = surveys / panel
    origin = quota / panel
    index = read(origin / "index.json")
    sites, replies = checks.get(origin, tag(k), index["rows"])
    fields = checks.index(origin, "sites")[tag(k)]
    verify(source / "index.json", fields["index"])
    groups = np.load(origin / (tag(k) + ".npy"), mmap_mode="r")
    assert array_digest(groups) == fields["layout"]
    return fields, sites, replies, groups


def request(surveys, quota, panel, workers, sizes=SIZES):
    source = surveys / panel
    origin = quota / panel
    (origin / "sites").mkdir(parents=True, exist_ok=True)
    verify(source / "index.json", read(surveys / "photo_seal.json")[panel])
    copyfile(source / "index.json", origin / "index.json")
    rows = read(origin / "index.json")["rows"]
    z = np.load(source / "prior.npy", mmap_mode="r")
    sig = read(source / "prior.json")
    verify(origin / "index.json", sig["index"])
    assert array_digest(z) == sig["values"]
    seals = {}
    for k in sizes:
        name = tag(k)

        def locate(i, size=k, group=name):
            r = rows[i]
            key = f"interlace-v1|{panel}|{r['uid']}|{group}"
            layout, loc = fixed_count.plan((r["h"], r["w"]), z[i], size, key)
            return layout.astype(np.uint8), loc

        with ThreadPoolExecutor(workers) as pool:
            design = list(pool.map(locate, range(len(z))))
        groups = np.stack([a[0] for a in design])
        loc = checks.sitepack([a[1] for a in design])
        del design
        assert np.all(np.diff(loc["ends"]) == k)
        groupfile = origin / (name + ".npy")
        dest = origin / "sites" / (name + ".npz")
        np.save(groupfile, groups)
        np.savez(dest, **loc)
        seals[name] = dict(
            count=len(loc["pixel"]),
            prior=sig["values"],
            index=sig["index"],
            sha=file_sha(dest),
            layout=array_digest(groups),
        )
        print(panel, name, len(loc["pixel"]), "sites", flush=True)
    save(origin / "sites.json", seals)


def seal_replies(quota, stage):
    data = {}
    for panel in PRIMARY:
        file = quota / panel / (stage + ".json")
        assert set(read(file)) == {tag(k) for k in SIZES}
        data[panel] = file_sha(file)
    save(quota / (stage + "_seal.json"), data)


def part(k, s):
    return run.stem(tag(k), s, "quota")


@torch.inference_mode()
def runblock(i, j, cohort, layout, cases, replies, seed, models):
    net = models.get("learned", seed)
    challenger = models.get("profile_unet", seed)
    batch = {key: [] for key in ARMS}
    records = []
    for a in range(i, j, BATCH):
        v = slice(a, min(a + BATCH, j))
        z = np.array(cohort.prior("prior")[v])
        f = prepare_features(np.array(cohort.rgb[v]), z, models.device)
        base = quantize(z.astype("float32").mean(1))
        loc, y = cases[v], replies[v]
        scores = fixed_count.predict(net, f, loc, y, layout[v], twofold=True)
        scores["profile_unet"] = quantize(
            convolution.predict(challenger, f, loc, y).cpu().numpy()
        )
        for key in ARMS:
            batch[key].append(scores[key])
        for m, (site, reply) in enumerate(zip(loc, y, strict=True)):
            valid = areas(site.shape)
            item = dict(sites=int(valid.sum()), checks=len(site.pixel), hits=int(reply.sum()))
            for key in ("stratum", "twofold", "unrestricted"):
                fixed = scores[key][m]
                item[key] = fixed_count.audit(valid, base[m], fixed, site, reply)
            other = fixed_count.audit(
                valid, base[m], scores["unrestricted"][m], site, reply, scores["stratum"][m]
            )
            for measure in ("gain", "miss"):
                item["unrestricted"][measure + "_withdraw"] = other[measure + "_estimate"]
            records.append(item)
    return {key: np.concatenate(blocks) for key, blocks in batch.items()}, records


def infer(args, cohort, k, models):
    panel = cohort.panel
    info, loc, y, layout = paths(args.surveys, args.quota, panel, k)
    reply = checks.index(args.quota / panel, "answers")[tag(k)]
    assert info["prior"] == read(args.surveys / panel / "prior.json")["values"]
    n = len(cohort.rows)
    for s in args.seeds:
        name = part(k, s)
        head = dict(
            panel=panel,
            index=info["index"],
            sites=info["sha"],
            prior=info["prior"],
            layout=info["layout"],
            replies=reply["sha"],
            size=k,
            seed=s,
        )
        log = args.output / panel / name
        target = args.maps / panel / name
        log.mkdir(parents=True, exist_ok=True)
        if (log / "job.json").exists() and read(log / "job.json") != head:
            raise ValueError("Input change")
        save(log / "job.json", head)
        blocks = {}
        tic = time.monotonic()
        for v in seq(n, run.CHUNK):
            slug = run.partkey(v.start)
            dest = log / (slug + ".json")
            if not dest.exists():
                maps, records = runblock(v.start, v.stop, cohort, layout, loc, y, s, models)
                run.persist(target, log, slug, maps, records)
            blocks[slug] = file_sha(dest)
            if v.start == 0:
                print(panel, name, "first block", round(time.monotonic() - tic, 1), flush=True)
        save(log / "complete.json", dict(n=n, task=head, blocks=blocks))
        print("SEALED", panel, name, n, round(time.monotonic() - tic, 1), flush=True)


def seal(args):
    entries = {}
    for panel in PRIMARY:
        responses = checks.index(args.quota / panel, "answers")
        n = len(read(args.quota / panel / "index.json")["rows"])
        for k in SIZES:
            for s in SEEDS:
                name = part(k, s)
                log = args.output / panel / name
                obj = read(log / "complete.json")
                assert n == obj["n"]
                assert obj["task"] == read(log / "job.json")
                assert obj["task"]["replies"] == responses[tag(k)]["sha"]
                for v in seq(n, run.CHUNK):
                    slug = run.partkey(v.start)
                    b = log / (slug + ".json")
                    verify(b, obj["blocks"][slug])
                    meta = read(b)
                    assert "audit" in meta and set(meta["seals"]) == set(ARMS)
                    assert (log / (slug + ".audit.zst")).is_file()
                    for m in ARMS:
                        assert (args.maps / panel / name / slug / (m + ".zst")).is_file()
                entries[panel + "/" + name] = file_sha(log / "complete.json")
    save(args.output / "map_seal.json", entries)
    print("Sealed quota", len(entries), file_sha(args.output / "map_seal.json"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("sites", "answers", "predict", "seal"))
    p.add_argument("work", type=Path)
    p.add_argument("--maps", type=Path, help="Root for all working maps")
    p.add_argument("--device", default="cuda")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--panels", nargs="+", default=PRIMARY)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.set_defaults(sam=None)
    args = p.parse_args()
    for key in ("surveys", "quota", "fitted"):
        setattr(args, key, args.work / key)
    args.output = args.work / "quota_ledger"
    if args.action == "sites":
        for panel in PRIMARY:
            request(args.surveys, args.quota, panel, args.workers)
        seal_replies(args.quota, "sites")
    elif args.action == "answers":
        for panel in PRIMARY:
            checks.answer(args.quota, panel, args.work / "datasets")
        seal_replies(args.quota, "answers")
    else:
        args.maps = args.maps / "quota"
        if args.action == "seal":
            seal(args)
            return
        setup(0)
        models = run.Models(args)
        for panel in args.panels:
            cohort = run.Study(panel, args)
            for k in SIZES:
                infer(args, cohort, k, models)
            del cohort


if __name__ == "__main__":
    main()
