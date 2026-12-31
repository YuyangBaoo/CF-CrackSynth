"""End-to-end checks on artificial photographs, synthetic references and sparse lists."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import checks, observations, tabulate
from . import evaluation as ev
from . import inference as run
from .design import FRACTIONS, Plan
from .files import array_digest, file_sha, save
from .fit import setup
from .network import Corrector
from .prediction import prepare_features, survey
from .proposal import cell_ids
from .resampling import indices, replay
from .scores import counts, far, histogram, summary


def fake(root, maps):
    panel = "dense"
    source = root / "surveys"
    stage = source / panel
    tag = "both-128-0"
    task = (tag, 0, "main", ev.CONTROLLED)
    for f in [stage / "answers", stage / "sites"]:
        f.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(0)
    n = 6
    rows = [
        dict(
            uid="test%d" % i,
            h=300 + i * 21,
            w=512 - i * 10,
            lot=i // 2,
            group=str(i),
            split="test" if i > 3 else "train",
            image=f"seq_{i}.png",
        )
        for i in range(n)
    ]
    rgb = rng.integers(0, 256, (n, 256, 256, 3), dtype=np.uint8)
    z = rng.normal(-3, 1, (n, 5, 256, 256)).astype("float16")
    np.save(stage / "rgb.npy", rgb)
    np.save(stage / "prior.npy", z)
    save(stage / "index.json", dict(rows=rows, grid=array_digest(rgb)))
    photo = file_sha(stage / "index.json")
    save(source / "photo_seal.json", {panel: photo})
    prior = array_digest(z)
    save(stage / "prior.json", dict(values=prior, key="prior", index=photo, n=n))
    loc = [checks.locations(panel, r, a, [(tag, Plan(128, 0))])[tag] for r, a in zip(rows, z)]
    where = stage / "sites" / (tag + ".npz")
    np.savez(where, **checks.sitepack(loc))
    site = file_sha(where)
    save(stage / "sites.json", {tag: dict(sha=site, index=photo, prior=prior)})
    save(source / "sites_seal.json", {panel: file_sha(stage / "sites.json")})
    truth = [
        rng.random((r["h"], r["w"])) < (0.0 if i == 0 else 0.03) for i, r in enumerate(rows)
    ]
    answers = [y.ravel()[s.pixel].astype(np.uint8) for y, s in zip(truth, loc)]
    reply = stage / "answers" / (tag + ".npy")
    np.save(reply, np.concatenate(answers))
    save(
        stage / "answers.json",
        {tag: dict(sha=file_sha(reply), sites=site, count=sum(map(len, answers)))},
    )
    save(source / "answers_seal.json", {panel: file_sha(stage / "answers.json")})
    read, labels = checks.get(stage, tag, rows)
    for a, b, u, v in zip(read, loc, labels, answers):
        for attr in ["pixel", "cell", "split", "pi"]:
            np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))
        np.testing.assert_array_equal(u, v)
    path = observations.Paths(root, maps)
    screen = root / "aux_ledger" / panel
    screen.mkdir(parents=True)
    bits = rng.integers(0, 256, (n, 5, 8192), dtype=np.uint8)
    np.savez(screen / "screen.npz", bits=bits)
    save(
        screen / "screen.json",
        dict(index=photo, sha=file_sha(screen / "screen.npz"), bits=array_digest(bits)),
    )
    out = path.outputs / panel
    out.mkdir(parents=True)
    full = np.stack(
        [
            np.bincount(cell_ids(y.shape).ravel(), weights=y.ravel(), minlength=65536).reshape(
                256, 256
            )
            for y in truth
        ]
    ).astype(np.uint8)
    np.save(out / "positive.npy", full)
    save(out / "reference.json", dict(positive=array_digest(full)))
    f = prepare_features(rgb, z, "cpu")
    base = ev.automatic(z)[0]
    net = Corrector().eval()
    scores, reports = survey(net, f, base, loc, answers, FRACTIONS)
    for name in ("distance_unet", "profile_unet"):
        scores[name] = rng.integers(-3000, 3000, (n, 256, 256), dtype=np.int16)
    log, folder = ev.jobpath(path, panel, task)
    log.mkdir(parents=True)
    run.persist(folder, log, "00000", scores, reports)
    save(
        log / "complete.json",
        dict(n=n, task=dict(index=photo), blocks={"00000": file_sha(log / "00000.json")}),
    )
    obj = ev.Context(path, panel)
    obj.measure(task)
    expected = np.stack([counts(y, l) for y, l in zip(truth, loc)])
    np.testing.assert_array_equal(expected, obj.t)
    for name in ev.CONTROLLED:
        with np.load(obj.out / ev.prefix(task) / (name + ".npz")) as a:
            manual = np.zeros((2, 65536), dtype=np.int64)
            removed = np.zeros_like(manual)
            old = np.zeros_like(manual)
            for i, (t, y, l) in enumerate(zip(expected, truth, loc)):
                z1 = scores[name][i]
                np.testing.assert_array_equal(
                    a["movement"][i], tabulate.transition(t, z1, base[i])
                )
                ok = np.ones_like(y)
                ok.ravel()[l.pixel] = False
                code = z1.ravel()[cell_ids(y.shape)]
                # Direct native scoring, without a tile-level population table.
                m = np.stack([y & ok, (~y) & ok])
                h = histogram(m, code)
                manual += h
                if i > 3:
                    old += h
                removed += histogram(far(t, l.cell), z1)
            for k, value in [("hist", manual), ("far_hist", removed), ("test_hist", old)]:
                np.testing.assert_array_equal(value, a[k])
            if name in FRACTIONS or name == "shared":
                assert int(a["miss"].sum()) == summary(manual)["miss"]
            if "lot_r1" in a:
                table = {k[4:]: a[k] for k in a.files if k.startswith("lot_")}
                np.testing.assert_array_equal(replay(table, indices(panel, 3)), a["lot_r1"])
    print("Sparse record, audit, ranking, buffer, mixed grids and lot replay passed")


if __name__ == "__main__":
    setup(0)
    with TemporaryDirectory() as tmp:
        fake(Path(tmp), Path(tmp) / "mockmaps")
