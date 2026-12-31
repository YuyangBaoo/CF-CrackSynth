"""Prospective design for the independent image collections. All keys are public."""

from dataclasses import dataclass
from hashlib import sha256

from .proposal import generator

PRIMARY = ("afri", "dense", "fresh", "pave")
SECONDARY = ("aero", "mixed")
DATASETS = PRIMARY + SECONDARY
FRACTIONS = {"quarter": 0.25, "half": 0.50, "most": 0.80}
SEEDS = (0, 1, 2)
ABLATIONS = (
    "image",
    "global",
    "radial",
    "bilateral",
    "distance",
    "appearance",
    "original",
    "disjoint",
    "copy",
)
MEASURES = ("shared", "quarter", "half", "most")
COMPETITORS = ("distance_unet", "profile_unet")
PRIMARY_CONTROL = "profile_unet"
FOCUS = 128
BATCH = 6
NBOOT = 5000
TARGET_SIZE = 32
CUTOFF = 0.995
HISTORIC = "cef9411136068d3d538453a0ee455fbbd4703b3c54aaf1a27c54b67388883b7e"


@dataclass(frozen=True)
class Plan:
    n: int
    draw: int
    rule: str = "both"

    def tag(self):
        return f"{self.rule}-{self.n}-{self.draw}"

    def key(self, panel, uid):
        return f"check-v1|{panel}|{uid}|{self.n}|{self.draw}|{self.rule}"

    def full(self):
        return self.n == FOCUS and self.draw == 0 and self.rule == "both"

    def secondary(self):
        return self.rule != "both"


def schemes(panel):
    if panel in SECONDARY:
        return (Plan(128, 0),)
    assert panel in PRIMARY
    return tuple(Plan(n, d) for n, a in [(128, 5), (32, 3)] for d in range(a)) + tuple(
        Plan(128, 0, r) for r in ["uniform", "within", "spread"]
    )


def worklots(panel, records):
    """Group by metadata, then greedily balance the number of photos in each lot."""
    groups = {}
    for r in records:
        groups.setdefault(r["group"], []).append(r["uid"])
    size = max(1, min(len(groups), round(len(records) / TARGET_SIZE)))
    lots = [[] for _ in range(size)]

    def order(g):
        h = sha256(f"work-v1|{panel}|{g}".encode("utf-8")).hexdigest()
        return (-len(groups[g]), h)

    for group in sorted(groups, key=order):
        min(lots, key=len).extend(sorted(groups[group]))
    return {uid: i for i, subset in enumerate(lots) for uid in subset}


def resampling(panel, count, replicates=NBOOT):
    """Return multinomial multiplicities, pairing all arms, seeds and draws in each lot."""
    import numpy as np

    rng = generator("lots-v1|" + panel, "bootstrap")
    return rng.multinomial(count, np.ones(count) / count, size=replicates)


def noise(plan, panel, uid, values):
    return values.astype(bool) ^ (
        generator(plan.key(panel, uid), "flip").random(len(values)) < 0.05
    )
