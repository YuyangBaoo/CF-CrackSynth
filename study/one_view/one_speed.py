"""Isolated resource check for one- and two-view fits.
Warm-up for each implementation, then matched source-specific repeats. Never touches a test sample.
"""

from pathlib import Path
import gc, os, sys, json, time, subprocess, platform
from importlib import metadata
import numpy as np, torch
import material as m, paired_changes as c, anchors, contexts as q, one_view as one
from one_identity import digest, load, save


def others():
    p = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        check=True,
        text=True,
    )
    return len(
        [v for v in p.stdout.strip().splitlines() if v.strip() and int(v.strip()) != os.getpid()]
    )


def versions():
    d = {}
    for k in [
        "numpy",
        "scipy",
        "scikit-image",
        "segmentation-models-pytorch",
        "torchvision",
        "pillow",
        "timm",
        "torch",
        "opencv-python",
        "duckdb",
    ]:
        try:
            d[k] = metadata.version(k)
        except metadata.PackageNotFoundError:
            pass
    return dict(
        python=platform.python_version(),
        packages=d,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0),
    )


ARMS = ("union", "one_conf", "direct", "one_direct")


def single_job(i, arm, xy, carriers, base, init):
    anchors.setup(0)
    net = m.model().cuda()
    net.load_state_dict(init)
    net.train()
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    assert others() == 0
    kind = arm.startswith("one_")
    folder = "single" if kind else "common"
    key = f"{i}_0_{arm}"
    original = load(Path(folder) / "fit" / (key + ".json"))
    registered = load("one_states.json")[key] if kind else load("models.json")["common"][key]
    assert original["state"] == registered["tensor"]
    common = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    t = time.perf_counter()
    rgb, y = one.single_edit(carriers, base, 0) if kind else c.shocks(carriers, base, 0)
    inp = c.from_uint(rgb, "hybrid")
    torch.cuda.synchronize()
    assembly = time.perf_counter() - t
    peak_assembly = torch.cuda.max_memory_allocated()
    del rgb
    fit = one.fit if kind else c.fit
    _, stats = fit(net, init, xy, inp, y, 0, arm)
    end_to_end = time.perf_counter() - t
    peak_updates = int(round(stats["peak_gib"] * 2**30))
    assert others() == 0
    assert stats["sha256"] == original["state"]
    assert (
        c.digest(inp) == original["production"]["inputs"]
        and c.digest(y) == original["production"]["targets"]
    )
    return dict(
        source=i,
        arm=arm,
        first_network_and_basis=common,
        assembly_seconds=assembly,
        update_seconds=stats["sec"],
        total_seconds=assembly + stats["sec"],
        including_setup_and_copy=end_to_end,
        peak_bytes=max(peak_assembly, peak_updates),
        peak_assembly=peak_assembly,
        peak_updates=peak_updates,
        state=stats["sha256"],
    )


def grouped(i, seq):
    t = m.D[i]
    _, carriers = q.support("tutproxy")
    _, xy = q.cache(t, "train", True)
    base = c.basis(xy[1])
    init = q.start(t, 0)
    for arm in seq:
        yield single_job(i, arm, xy, carriers, base, init)


def compare(out):
    values = []
    for i in range(5):
        for j in range(3):
            d = load(Path(out) / f"{i}_{j}.json")
            assert len(d) == 4 and set(z["arm"] for z in d) == set(ARMS)
            values.append({z["arm"]: z for z in d})
    numbers = {}
    for k in (
        "assembly_seconds",
        "update_seconds",
        "total_seconds",
        "including_setup_and_copy",
        "peak_bytes",
        "peak_assembly",
        "peak_updates",
        "first_network_and_basis",
    ):
        a = np.array([[g[arm][k] for arm in ARMS] for g in values])
        r = a[:, 1] / a[:, 0]
        numbers[k] = dict(
            medians=dict(zip(ARMS, np.median(a, 0).tolist())),
            matched_ratios=r.tolist(),
            median_ratio=float(np.median(r)),
            range=[float(r.min()), float(r.max())],
        )
    passed = all(numbers[z]["median_ratio"] <= 0.80 for z in ("total_seconds", "peak_bytes"))
    return dict(matched=15, targets_met=passed, benchmarks=numbers)


def run(out):
    dest = Path(out)
    dest.mkdir(exist_ok=True)
    anchors.setup(0)
    assert others() == 0
    setup = versions()
    setup["threads"] = torch.get_num_threads()
    if (dest / "environment.json").exists():
        assert setup == load(dest / "environment.json")
    else:
        save(dest / "environment.json", setup)
    for v in grouped(3, ARMS):
        print("warm-up", v["arm"], round(v["total_seconds"], 2), flush=True)
    for j in range(3):
        for i in range(5):
            p = dest / f"{i}_{j}.json"
            start = (5 * j + i) % 4
            seq = ARMS[start:] + ARMS[:start]
            if p.exists():
                old = load(p)
                assert [z["arm"] for z in old] == list(seq) and all(z["source"] == i for z in old)
                continue
            data = []
            for z in grouped(i, seq):
                data.append(z)
                print(
                    i,
                    j,
                    z["arm"],
                    round(z["total_seconds"], 2),
                    round(z["peak_bytes"] / 2**30, 2),
                    flush=True,
                )
            save(p, data)
    result = compare(dest)
    save(dest / "summary.json", result)
    print(result["targets_met"], result["matched"], flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
