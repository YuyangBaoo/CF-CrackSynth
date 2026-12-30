"""Post-fit check on the exact training grids.
Study how the labels of an occupied carrier conflict with three learning rules.
This does not access any of the prospective evaluation partitions.
"""

from pathlib import Path
import json, time, sys, os, argparse, csv
import numpy as np, torch
import material as m, scenes, contexts as q, paired_changes as c
import intervention as it


def get(f):
    return json.loads(Path(f).read_bytes())


def native(tag, archive):
    ids, rgb = q.support(tag)
    if tag == "tutproxy":
        f, z = m.open_archive(archive)
        with f, z:
            rows = {e["sample_id"]: e for e in m.dev_split(z)[1]}
            x, y = m.arr(z, [rows[i] for i in ids], need_mask=True)
            assert np.array_equal(rgb, x)
    elif tag == "cif336":
        with np.load(archive, allow_pickle=False) as z:
            assert z["ids"].tolist() == ids and z["rgb"].item() == c.digest(rgb)
            y = z["label"]
    else:
        assert tag in q.D
        names, (x, ref) = q.cache(tag, "train", True)
        index = [names.index(t) for t in ids]
        assert np.array_equal(x[index], rgb)
        y = ref[index]
    assert y.shape == rgb.shape[:3] and y.dtype == np.bool_
    return ids, rgb, y


def write(rows, dest):
    partial = dest.with_suffix(".tmp")
    with partial.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    partial.rename(dest)


def nn(m):
    return m.flatten(1).sum(1)


def values(y, ok, a, b, e, f, va, vb, index):
    assert not (a & ~e).any() and not (b & ~f).any()
    u = ~a & ~b
    both = (a | y) ^ (b | y)
    out = {
        "native": nn(y),
        "overlap": nn(a & b),
        "one": nn(a ^ b),
        "untouched": nn(u),
        "uncovered_native": nn(u & y),
        "positive_labels": nn(a) + nn(b),
        "direct_errors": nn(y & ~a) + nn(y & ~b),
        "direct_den": nn(~a) + nn(~b),
        "screened_errors": nn(y & ok & ~e) + nn(y & ok & ~f),
        "screened_den": nn(ok & ~e) + nn(ok & ~f),
        "edge_removed_errors": nn(y & ~e) + nn(y & ~f),
        "edge_removed_den": nn(~e) + nn(~f),
        "agreement_violations": nn(u & both),
        "signed_violations": nn(y & (a ^ b)),
        "edges": nn((e | f) & u),
        "wider_errors": nn(u & ((e | y) ^ (f | y))),
        "digital_halo": nn(u & (va | vb)),
        "digital_imbalance": nn((~y) & u & (va ^ vb)),
        "invisible_core": nn(a & ~va) + nn(b & ~vb),
        "visible_change": nn(va) + nn(vb),
        "m": nn(~b),
        "k": nn(y & ~b),
    }
    assert not out["agreement_violations"].any()
    assert torch.equal(out["direct_errors"], 2 * out["uncovered_native"] + out["signed_violations"])
    u0, h, m0, k = (out[key].double() for key in ("untouched", "uncovered_native", "m", "k"))
    out["bound"] = torch.minimum(h, m0 - k) + torch.minimum(u0 - h, k)
    out["expected"] = h + (u0 - 2 * h) * k / m0.clamp_min(1)
    out["variance"] = (
        k * (m0 - k) * (m0 * u0 - (u0 - 2 * h).square()) / (m0.square() * (m0 - 1)).clamp_min(1)
    )
    for label, r in [("reassigned", 0), ("in_block", 16)]:
        perm = c.assignment(b, index[label], r)
        py = c.reindex(y, perm)
        assert torch.equal(b, c.reindex(b, perm))
        n = nn(u & ((y | a) ^ (py | b)))
        assert torch.equal(n, nn(u & (y ^ py))) and (n <= out["bound"]).all()
        assert torch.equal(nn(py & ~b) + nn(y & ~a), out["direct_errors"])
        out[label] = n
    return {k: t.cpu().numpy() for k, t in out.items()}


@torch.no_grad()
def measure(source, tag, inputs, dst, folder):
    ids, rgb, y = inputs
    _, (_, lab) = q.cache(source, "train", True)
    source_id = q.D.index(source)
    dx = str(source_id) + (str(q.D.index(tag)) if tag in q.D else "")
    prefix = f"{source_id}_{tag}"
    target = Path(dst) / prefix
    target.mkdir(parents=True, exist_ok=True)
    if tag != "cif336":
        fits = [(seed, Path(folder) / "fit" / f"{dx}_{seed}_union.json") for seed in range(3)]
        assert all(file.exists() for seed, file in fits)
        assert all(get(file)["carrier_digest"] == scenes.ids_digest(ids) for seed, file in fits)
    else:
        fits = []
    ok = np.stack([scenes.safe(p) for p in scenes.get_preds(q.start(source, 0), rgb, True, "cuda")])
    assert ok.shape == y.shape and ok.dtype == np.bool_
    teacher = target / "teacher.csv"
    if not teacher.exists():
        entries = [
            dict(
                source=source,
                carrier=m.sid(name),
                native=int(gt.sum()),
                allowed=int(t.sum()),
                missed=int((gt & t).sum()),
                cells=int(gt.size),
                clearance=scenes.clearance(t),
            )
            for name, gt, t in zip(ids, y, ok, strict=True)
        ]
        write(entries, teacher)
    print("screen", tag, source, int(y.sum()), int(ok.sum()), int((y & ok).sum()), flush=True)
    if not fits:
        return
    base = c.basis(lab)
    gy = torch.as_tensor(y[:, None], device="cuda")
    safe = torch.as_tensor(ok[:, None], device="cuda")
    original = torch.as_tensor(rgb, device="cuda").permute(0, 3, 1, 2)
    for seed, file in fits:
        out = target / f"{seed}.csv"
        if out.exists():
            continue
        row = get(file)
        bank = row["production"]
        assert row["seed"] == seed and row["source"] == source and row["target"] == tag
        screen = get(Path(folder) / "fit" / f"{dx}_{seed}_direct_screened.json")
        assert screen["production"] == bank
        raw, masks, full = c.shocks(rgb, base, seed, with_support=True)
        assert (c.digest(raw), c.digest(masks), c.digest(full)) == tuple(
            bank[k] for k in ("full_rgb", "targets", "support")
        )
        order = it.epochs(64, 800, 70211 + seed)
        check = safe[order].float().mean()
        assert abs(check.item() - screen["eligible"]) < 1.0e-7
        rng = {
            name: torch.Generator(device="cuda").manual_seed(513058 + seed)
            for name in ("reassigned", "in_block")
        }
        data = []
        for start in range(0, 800, 8):
            sl = slice(start, start + 8)
            ix = order[sl]
            v = (raw[sl] != original[ix][:, None]).any(dim=2, keepdim=True)
            col = values(
                gy[ix], safe[ix], *masks[sl].unbind(1), *full[sl].unbind(1), *v.unbind(1), rng
            )
            for j in range(8):
                data.append(
                    dict(
                        source=source,
                        carrier=m.sid(ids[ix[j]]),
                        seed=seed,
                        step=start + j,
                        cells=256 * 256,
                        **{k: v[j].item() for k, v in col.items()},
                    )
                )
        write(data, out)
        print(
            "audited",
            tag,
            source,
            seed,
            len(data),
            sum(t["reassigned"] for t in data),
            round(sum(t["expected"] for t in data), 2),
            flush=True,
        )
        del raw, masks, full


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("dst")
    ap.add_argument("tag")
    ap.add_argument("--archive")
    ap.add_argument("--sources", default="01234")
    a = ap.parse_args()
    for tag in q.D if a.tag == "history" else [a.tag]:
        records = native(tag, a.archive)
        print(tag, scenes.ids_digest(records[0]), c.digest(records[1]), c.digest(records[2]))
        for sid in a.sources:
            if tag != q.D[int(sid)]:
                measure(q.D[int(sid)], tag, records, a.dst, a.folder)
    print("complete")
