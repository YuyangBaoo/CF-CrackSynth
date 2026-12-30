"""Read-only identity audit of the one-view reductions and the already declared experiments.
Run 'states' on the fully trained project before acquiring either new archive.
"""

import hashlib, json, sys
from pathlib import Path

MODES = (
    "one_conf",
    "one_direct",
    "one_pos",
    "one_entropy",
    "one_noratio",
    "one_nolog",
    "one_positive_ratio",
    "one_band",
    "one_screened",
    "one_shannon",
    "one_pu",
)
DOMAIN_SIZES = {"concrete": 379, "distress": 231}
CODES = {"concrete": 918731, "distress": 918732}


def digest(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(p):
    return json.loads(Path(p).read_bytes())


def save(p, r):
    with Path(p).open("x", encoding="utf8", newline="\n") as f:
        json.dump(r, f, allow_nan=False, indent=1, sort_keys=True)
        f.write("\n")


def states(dest):
    import anchors, material as m, generalize as gen

    old = load("models.json")["common"]
    specs = load("lock.json")
    gate = load("single_decision.json")
    assert gate["go"] and list(m.D) == specs["sources"]
    assert specs["models_sha256"] == digest("models.json")
    registered = {}
    for i, source in enumerate(m.D):
        for seed in range(3):
            prefix = f"{i}_{seed}_"
            ref = old[prefix + "union"]
            path = Path("common/fit") / (prefix + "union.json")
            assert digest(path) == ref["record"]
            match = load(path)
            basis = None
            for mode in MODES:
                key = prefix + mode
                f = Path("single/fit") / (key + ".json")
                row = load(f)
                assert row["state"] == row["fit"]["sha256"]
                assert (
                    row["arm"],
                    row["source"],
                    row["seed"],
                    row["view"],
                    row["base"],
                    row["target"],
                ) == (mode, source, seed, "hybrid", "real", "tutproxy")
                assert all(
                    row[b] == match[b]
                    for b in ("anchor", "source_digest", "carrier_digest", "view")
                )
                assert row["source_val"]["uid_digest"] == ref["calibration"]
                h = row["production"]
                test = h["audit"]
                assert test["pair_grid"] == match["production"]["full_rgb"]
                assert (
                    test["pair_targets"] == match["production"]["targets"]
                    and test["first_grid"] == h["inputs"]
                )
                values = [h[b] for b in ("inputs", "targets", "full_rgb")]
                if basis is None:
                    basis = values
                assert basis == values
                if seed == 0 and mode in MODES[:2]:
                    pilot = gate["first"][str(i)]
                    assert (
                        row["state"] == pilot["state"][MODES.index(mode)]
                        and h["inputs"] == pilot["first"]
                        and h["targets"] == pilot["targets"]
                    )
                state = gen.load_state(row, "single/weights")
                assert anchors.state_hash(state) == row["state"]
                assert row["fit"]["steps"] == 100 and row["fit"]["batch"] == 8
                registered[key] = dict(
                    record=digest(f),
                    arm=mode,
                    source=source,
                    seed=seed,
                    view=row["view"],
                    tensor=row["state"],
                    cut=row["source_val"]["threshold"],
                    calibration=ref["calibration"],
                )
                del state
    assert len(registered) == 165
    save(dest, registered)
    print("verified", len(registered), digest(dest))


def prior_index(base):
    # The small descriptor files come entirely from the four earlier acquisitions.
    names = ["bridge", "uk", "nccd", "lsu", "bridge_support", "lsu_support"]
    out = {}
    for name, n in zip(names, [975, 100, 5388, 112, 64, 64]):
        home = Path(base) / name
        raw = load(home / "raw.json")
        assert len(raw["rows"]) == n and digest(home / "small.npy") == raw["files"]["small"]
        out[name] = dict(n=n, record=digest(home / "raw.json"), descriptors=raw["files"]["small"])
    return out


def lock(folder, target):
    old = load("lock.json")
    gate = load("single_decision.json")
    assert gate["go"] is True
    state = load("one_states.json")
    assert len(state) == 165
    earlier = load("scoring.json")
    assert earlier["lock"] == digest("lock.json") and old["models_sha256"] == digest("models.json")
    scripts = "one_identity one_view validate_one one_gate screen_loss dev_match one_reader one_score one_result one_speed one_native one_checks one_support group_summary field_values paired_history".split()
    records = "ONE_PROTOCOL.md one_plan.json single_decision.json one_states.json pilot_exact.json later_profile_plan.json".split()
    arm = "common/union"
    rules = dict(
        domain="concrete",
        others=["distress"],
        n=DOMAIN_SIZES,
        streams=CODES,
        draws=10000,
        percentiles=[0.0125, 0.9875],
        minimum_joint=9500,
        retain_at_least=0.9,
        grid=256,
        rank_metric="R1",
        fpr=0.01,
        arms=["single/one_conf", "single/one_direct", arm],
        bounds=[0, -0.005],
        larger_than=0.01,
        cost_ratio=0.80,
    )
    m = dict(
        study="Single-view reduction. Additional independent test of resource and transfer criteria.",
        stage="Before acquiring images or masks.",
        rules=rules,
        prior={
            "registration": digest("lock.json"),
            "evaluation": digest("scoring.json"),
            "models": digest("models.json"),
            "fields": prior_index(folder),
        },
        files={k: digest(k) for k in [*(s + ".py" for s in scripts), *records]},
        cohort_sha256=digest("one_sources.json"),
    )
    save(target, m)
    print(digest(target))


def verify(file="one_lock.json"):
    plan = load(file)
    for name, h in plan["files"].items():
        assert digest(name) == h, name
    assert plan["cohort_sha256"] == digest("one_sources.json")
    a = plan["prior"]
    for k, f in [
        ("registration", "lock.json"),
        ("evaluation", "scoring.json"),
        ("models", "models.json"),
    ]:
        assert a[k] == digest(f), f
    assert sum(r["n"] for r in a["fields"].values()) == 6703
    assert plan["rules"]["n"] == DOMAIN_SIZES and plan["rules"]["streams"] == CODES
    assert load("single_decision.json")["go"]
    assert set(load("one_states.json")) == {
        f"{i}_{j}_{m}" for i in range(5) for j in range(3) for m in MODES
    }
    print("verified", digest(file), len(plan["files"]))


if __name__ == "__main__":
    {"states": states, "lock": lock, "verify": verify}[sys.argv[1]](*sys.argv[2:])
