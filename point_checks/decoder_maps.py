"""Secondary comparison of direct point prompts and post-decoder correction.

Consume only the sealed RGB, priors, locations and replies. Each image
embedding serves all variants of this comparison, including all three fits.
Use the same image-only checkpoint to obtain every withdrawal on that map.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from . import checks, detectors, fit, prediction, sam_train
from .audit import held_area, quantize, report
from .decoder_config import METHODS, ROLE, TAG
from .design import DATASETS, SEEDS
from .files import file_sha, read, save, seq, verify
from .inference import CHUNK, Study, partkey, persist, stem
from .proposal import areas


def paths(args, panel, seed):
    name = stem(TAG, seed, ROLE)
    return args.output / panel / name, args.maps / panel / name


class Decoders:
    def __init__(self, checkpoint, fitted, direct, image, seeds):
        self.model = detectors.sam(checkpoint)
        base = self.model.model.sam_mask_decoder
        self.direct = {}
        self.image = {}
        self.net = {}
        self.sources = {}
        for s in seeds:
            self.direct[s] = sam_train.load_state(base, direct, s)
            self.image[s] = sam_train.load_state(base, image, s)
            self.net[s] = fit.restore(fitted, "learned", s)
            self.sources[s] = {}
            for key, parent, stemfile in (
                ("direct", direct, "sam_decoder"),
                ("image", image, "sam_decoder"),
                ("head", fitted, "learned"),
            ):
                prefix = parent / f"{stemfile}_{s}"
                self.sources[s][key] = file_sha(prefix.with_suffix(".pt"))
                if key != "head":
                    meta = read(prefix.with_suffix(".json"))
                    assert meta["steps"] == sam_train.STEPS and meta["parameters"] == 3506560
            assert self.sources[s]["direct"] != self.sources[s]["image"]

    def apply(self, net, first, pos=None, reply=None):
        self.model.model.sam_mask_decoder = net
        xy = (
            None
            if pos is None
            else [np.stack([x % 256, x // 256], 1).astype("float32") for x in pos]
        )
        y = None if reply is None else [x.astype("int32") for x in reply]
        a = self.model.predict_batch(
            point_coords_batch=xy,
            point_labels_batch=y,
            mask_input_batch=[l[None].astype("float32") for l in first],
            multimask_output=False,
            return_logits=True,
        )
        out = np.stack(a[0])[:, 0]
        assert out.shape == first.shape and np.isfinite(out).all()
        return out

    def one(self, seed, rgb, z, loc, labels):
        first = z.astype(np.float32).mean(1)
        base = quantize(first)
        take = [x.split < 0.5 for x in loc]
        points = [x.cell for x in loc]
        full = self.apply(self.direct[seed], first, points, labels)
        split = self.apply(
            self.direct[seed],
            first,
            [u[v] for u, v in zip(points, take, strict=True)],
            [u[v] for u, v in zip(labels, take, strict=True)],
        )
        raw = self.apply(self.image[seed], first)
        fields = 0.5 * (z.astype(np.float32) + raw[:, None])
        f = prediction.prepare_features(rgb, fields, "cuda")
        maps, audits = prediction.survey(self.net[seed], f, base, loc, labels, {"half": 0.5})
        control = quantize(split)
        output = dict(
            dec_direct=quantize(full),
            dec_split=control,
            dec_image=quantize(raw),
            dec_blend=quantize(fields.mean(1)),
            late=maps["shared"],
            late_half=maps["half"],
        )
        for j, (v, response, row) in enumerate(zip(loc, labels, audits, strict=True)):
            hidden = held_area(areas(v.shape), v.cell)
            row["late"] = row.pop("shared")
            row["late_half"] = row.pop("half")
            row["dec_split"] = report(
                hidden,
                base[j],
                control[j],
                v,
                response,
                control[j].ravel()[v.cell],
                fraction=0.5,
            )
        return output, audits


@torch.inference_mode()
def run(args, panel, nets):
    study = Study(panel, args)
    z = study.prior("prior")
    loc, y = checks.get(study.root, TAG, study.rows)
    records = {}
    sites = checks.index(study.root, "sites")[TAG]
    ans = checks.index(study.root, "answers")[TAG]
    assert sites["prior"] == read(study.root / "prior.json")["values"]
    n = len(y)
    tic = time.monotonic()
    for s in args.seeds:
        h = dict(
            tag=TAG,
            role=ROLE,
            seed=s,
            panel=panel,
            sites=sites["sha"],
            replies=ans["sha"],
            index=sites["index"],
            prior=sites["prior"],
            models=nets.sources[s],
        )
        log, _ = paths(args, panel, s)
        p = log / "job.json"
        if p.is_file():
            assert h == read(p)
        else:
            save(p, h)
        records[s] = dict(task=h, n=n, blocks={})
    for block in seq(n, CHUNK):
        key = partkey(block.start)
        pending = [
            s for s in args.seeds if not (paths(args, panel, s)[0] / (key + ".json")).exists()
        ]
        outputs = {s: [] for s in pending}
        readings = {s: [] for s in pending}
        if pending:
            for start in range(block.start, block.stop, 4):
                sl = slice(start, min(block.stop, start + 4))
                rgb = np.array(study.rgb[sl])
                nets.model.set_image_batch([np.ascontiguousarray(x) for x in rgb])
                for s in pending:
                    m, r = nets.one(s, rgb, np.array(z[sl]), loc[sl], y[sl])
                    outputs[s].append(m)
                    readings[s].extend(r)
        for s in args.seeds:
            log, path = paths(args, panel, s)
            if s in pending:
                all_maps = {k: np.concatenate([r[k] for r in outputs[s]]) for k in METHODS}
                persist(path, log, key, all_maps, readings[s])
            records[s]["blocks"][key] = file_sha(log / (key + ".json"))
        if block.start == 0 or block.stop % 240 == 0 or block.stop == n:
            print(panel, block.stop, "/", n, round(time.monotonic() - tic, 1), flush=True)
    for s in args.seeds:
        log, _ = paths(args, panel, s)
        p = log / "complete.json"
        if p.exists():
            assert records[s] == read(p)
        else:
            save(p, records[s])


def seal(args):
    jobs = {}
    for panel in args.panels:
        root = args.surveys / panel
        n = len(read(root / "index.json")["rows"])
        answers = checks.index(root, "answers")[TAG]
        sites = checks.index(root, "sites")[TAG]
        for s in SEEDS:
            log, path = paths(args, panel, s)
            job = read(log / "complete.json")
            assert job["task"] == read(log / "job.json") and job["n"] == n
            header = job["task"]
            assert header["index"] == file_sha(root / "index.json")
            assert header["sites"] == sites["sha"] and header["replies"] == answers["sha"]
            assert header["seed"] == s and header["role"] == ROLE
            assert set(job["blocks"]) == {partkey(v.start) for v in seq(n, CHUNK)}
            for v in seq(n, CHUNK):
                k = partkey(v.start)
                p = log / (k + ".json")
                verify(p, job["blocks"][k])
                values = read(p)
                assert set(values["seals"]) == set(METHODS)
                assert "audit" in values and (log / (k + ".audit.zst")).exists()
                for name, (count, h) in values["seals"].items():
                    assert count == v.stop - v.start and len(h) == 64
                    assert (path / k / (name + ".zst")).is_file()
            jobs[panel + "/" + log.name] = file_sha(log / "complete.json")
    save(args.output / "map_seal.json", jobs)
    print(
        "Sealed", len(jobs), "decoder jobs", file_sha(args.output / "map_seal.json"), flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("surveys", "maps", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--panels", nargs="+", default=DATASETS)
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--fitted", type=Path)
    p.add_argument("--direct", type=Path)
    p.add_argument("--image", type=Path)
    p.add_argument("--seal", action="store_true")
    a = p.parse_args()
    if a.seal:
        seal(a)
    else:
        fit.setup(0)
        decoders = Decoders(a.checkpoint, a.fitted, a.direct, a.image, a.seeds)
        for k in a.panels:
            run(a, k, decoders)
