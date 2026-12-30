"""Post hoc sensitivity of the two-view experiment to negative halo labels.

This module only reads the archived study, uses one new output directory,
and never writes checkpoints or photographs or labels. Use the
original CUDA environment to compare hashes exactly. No test metric or
image enters a training choice. The pilot is reused once in the full set.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import hashlib
import json
import sys
import time


ARMS = ("v6_unlinked", "v6", "within", "support")
PILOT = ("crackls315", "cfd", 0)
ORIGINAL = "3326c8f563e3b88be8437db07ebad8a70eb975d96f5c1df499928e65dd1bb539"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def design():
    return dict(
        stage="Post hoc sensitivity on the five historical collections only. No tuning.",
        factor="Omit M minus C only from the inserted segmentation loss in both its terms.",
        fixed="Source, native, edge, link weights, loss domains for linking, inputs, order, validation rule, optimizer and 100 updates unchanged.",
        margin="Core for v6 and within. Support for support. None for v6_unlinked.",
        groups="Each fitted model uses the existing real-only anchor, teacher, ranker and 64 draws.",
        fits="All four arms for 20 ordered transfers and three seeds. Original records are the paired controls.",
        emphasis=["support minus v6", "v6 minus v6_unlinked", "v6 minus within"],
        metrics="Recall at 1% FPR, precision there, AP, sensitivity at 0.5% and 2%, source cutoff and structural measures.",
        aggregation="Outcomes averaged over three runs per transfer and then equally across 20 transfers. Report signs and changes, without new superiority claims.",
        pilot=list(PILOT),
        arms=list(ARMS),
        fit_code=sha(__file__),
        original=ORIGINAL,
    )


@contextmanager
def omit_halo(lc):
    """Alter one argument only during the inserted-view segmentation call.
    Source replay and native-view gradients still use the original functions.
    Context managers restore all symbols even on early termination.
    """
    import anchors

    old_seg = anchors.seg
    old_special = lc.special

    def modified(net, im, roi, arm):
        assert arm in ARMS
        called = 0

        def change(logits, truth, mask):
            nonlocal called
            called += 1
            return old_seg(logits, truth, mask & (roi["core"] | ~roi["support"]))

        with patch.object(anchors, "seg", change):
            value = old_special(net, im, roi, arm)
        assert called == 1
        return value

    with patch.object(lc, "special", modified):
        yield
    assert lc.special is old_special and anchors.seg is old_seg


def unit(lc):
    """A nonempty halo is unsupervised by the inserted mask after the edit.
    Lifting over the entire support still produces a gradient on that halo.
    Removing only this loss must leave the native gradient exactly unchanged.
    """
    import torch

    torch.manual_seed(9)
    image = torch.zeros(1, 2, 4, 4, 3, requires_grad=True)
    core = torch.zeros((1, 1, 4, 4), dtype=torch.bool)
    support = core.clone()
    core[:, :, 1, 1] = True
    support[:, :, 1:3, 1:3] = True
    validity = torch.ones_like(core)
    validity[:, :, 3, 3] = False
    roi = dict(placement=validity, core=core, support=support, edge=core & False)

    def predict(x):
        return x[:, :1]

    def grad(arm):
        loss = lc.special(predict, image, roi, arm)
        return torch.autograd.grad(loss, image)[0][0, :, :, :, 0]

    for arm in ARMS:
        before = grad(arm)
        with omit_halo(lc):
            after = grad(arm)
        assert torch.equal(before[0], after[0])
        assert before[1, 1, 2] != 0
        if arm == "support":
            assert after[1, 1, 2] < 0
        else:
            assert after[1, 1, 2] == 0
        assert after[1, 1, 1] < 0 and after[1, 3, 3] == 0


def geometry(bank):
    import numpy as np

    assert len(bank) == 64
    total = changed = nonempty = 0
    for x in bank:
        v, c, m = [x[k] for k in ("placement", "core", "support")]
        assert np.all(c <= m) and np.all(m <= v)
        a, b = x["images"][:2]
        altered = np.any(a != b, axis=2)
        halo = m & ~c
        assert not np.any(altered & ~m)
        assert np.array_equal(v & (c | ~m), (v & ~m) | c)
        total += int(halo.sum())
        changed += int((altered & halo).sum())
        nonempty += int(np.any(altered & halo))
    return dict(halo=total, changed=changed, pairs_changed=nonempty)


def run(args):
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled.")
    sys.path[:0] = [str(args.core), str(args.records)]
    import anchors, material as m, matrix, trainlab as tl, scenes, scorelab as sl
    import link_control as lc

    assert sha(lc.__file__) == ORIGINAL
    unit(lc)
    selection = matrix.readlock(args.dev)
    assert selection["cap"] == 64 and selection["rho"] == 1
    pilot = args.mode == "pilot"
    out = args.out
    tl.dump(out / "design.json", design())
    key = sha(out / "design.json")
    if not pilot:
        old = tl.read(out / "pilot.json")
        assert old["plan"] == key and len(old["files"]) == 1
        assert all(sha(out / k) == h for k, h in old["files"].items())
    raw, z = m.open_archive(args.archive)
    checks = {}
    rgb = {}
    test = {}
    cals = {}
    t0 = time.monotonic()
    with raw, z:
        for s in [PILOT[0]] if pilot else m.D:
            anchors.setup(0)
            ids, xy = matrix.samples(z, s, labeled=True)
            pre = matrix.anchors_for(z, s, "A", args.anchors)
            replay, csf = matrix.replay_source(z, xy, "A", 64)
            weights = {i: anchors.state_hash(ck) for i, ck in pre.items()}
            for t in [PILOT[1]] if pilot else m.D:
                if t == s:
                    continue
                anchors.setup(0)
                ref = tl.route(args.records / "models", "A", s, t)
                if t not in rgb:
                    rgb[t] = matrix.samples(z, t)
                tid, tx = rgb[t]
                assert not set(ids) & set(tid)
                regime = dict(
                    branch="A",
                    source=s,
                    target=t,
                    selection=selection,
                    source_ids=scenes.ids_digest(ids),
                    target_ids=scenes.ids_digest(tid),
                    ranker=weights[1],
                    teacher=weights[0],
                    replay_csf=csf,
                )
                assert tl.read(ref / "design.json") == json.loads(json.dumps(regime))
                bank, log = scenes.bank(
                    tx, tid, xy[1], ids, pre, K=64, random_order=False
                )
                log["summary"] = scenes.summary(bank, log, 64)
                assert tl.read(ref / "rank.json") == log
                halo = geometry(bank)
                for i in range(1) if pilot else range(3):
                    first = (s, t, i) == PILOT
                    dest = out / "fits" / f"{s}_to_{t}" / f"{i}.json"
                    note = dict(
                        source=s,
                        target=t,
                        seed=i,
                        bank=log["digest"],
                        anchor=weights[i],
                        pilot=first,
                        plan=key,
                        geometry=halo,
                    )
                    old = tl.read(
                        tl.route(args.records / "links", "A", s, t) / (str(i) + ".json")
                    )
                    assert all(
                        old[k] == note[k]
                        for k in ["source", "target", "seed", "bank", "anchor"]
                    )
                    if not dest.exists():
                        assert first == pilot
                        start = lc.utc()
                        print("begin", s, t, i, flush=True)
                        baseline = {}
                        trained = {}
                        meta = {}
                        if pilot:
                            for a in ARMS:
                                state, info = lc.update(pre[i], replay, bank, i, a)
                                fit = old["records"][a]["training"]
                                assert (
                                    fit["sha256"] == info["sha256"]
                                    and fit["loss"] == info["loss"]
                                )
                                baseline[a] = state
                                print("control", a, info["sha256"][:10], flush=True)
                        with omit_halo(lc):
                            for a in ARMS:
                                state, info = lc.update(pre[i], replay, bank, i, a)
                                assert info["sha256"] == anchors.state_hash(state)
                                trained[a] = state
                                meta[a] = info
                                if pilot:
                                    print("masked", a, info["sha256"][:10], flush=True)
                        cutoff = lc.utc()
                        if t not in test:
                            test[t] = sl.items(z, t, "test")
                        if s not in cals:
                            cals[s] = sl.calibration(z, s)
                        result = {}
                        for a in ARMS:
                            if pilot:
                                refval = lc.evaluate(
                                    baseline[a], a, i, test[t], cals[s]
                                )
                                assert all(
                                    old["records"][a][k] == v for k, v in refval.items()
                                )
                            metrics = lc.evaluate(trained[a], a, i, test[t], cals[s])
                            result[a] = dict(training=meta[a], **metrics)
                        tl.dump(
                            dest,
                            dict(
                                **note,
                                started=start,
                                cutoff=cutoff,
                                finished=lc.utc(),
                                controls={
                                    a: old["records"][a]["training"]["sha256"]
                                    for a in ARMS
                                },
                                records=result,
                            ),
                        )
                        del trained, state, baseline
                    record = tl.read(dest)
                    assert all(record[k] == v for k, v in note.items())
                    assert set(record["records"]) == set(ARMS)
                    checks[dest.relative_to(out).as_posix()] = sha(dest)
                    print(
                        "checked",
                        len(checks),
                        s,
                        t,
                        i,
                        round(time.monotonic() - t0, 1),
                        flush=True,
                    )
                del bank
    assert len(checks) == (1 if pilot else 60)
    receipt = out / (args.mode + ".json")
    if not receipt.exists():
        tl.dump(receipt, dict(plan=key, utc=lc.utc(), files=checks))
    assert tl.read(receipt)["files"] == checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pilot", "run"])
    for f in ("archive", "anchors", "records", "core", "dev", "out"):
        parser.add_argument(f, type=Path)
    run(parser.parse_args())
