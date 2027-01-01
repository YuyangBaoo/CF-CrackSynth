"""Derive independent checks, get responses and evaluate five earlier screening rules."""
from pathlib import Path
from types import SimpleNamespace
import sys

from point_checks import priors, checks, fit, inventory
from point_checks.design import Plan
from point_checks.files import verify
from collections_data import ORDER, Source

ROOT = Path("surveys")
DRAW = range(3)


def plans(panel):
    for d in DRAW:
        plan = Plan(128, d)
        yield plan.tag(), "prior", plan


def phase(name, panels):
    checks.plans = plans
    if name == "prior":
        priors.build(ROOT, panels, Path("reference/U-MiT_best_val.pth"), None, "cuda", "prior")
    elif name == "screen":
        from point_checks.additional_maps import screen
        fit.setup(0)
        nets = priors.restore(Path("A"), 0, "cuda")
        for k in panels:
            rows, x = inventory.load(ROOT / k)
            screen(SimpleNamespace(output=Path("teachers"),device="cuda"),
                   SimpleNamespace(root=ROOT / k,panel=k,rows=rows,rgb=x), nets)
    elif name == "sites":
        for k in panels:
            checks.pack_sites(ROOT, k)
    elif name == "answers":
        checks.Archive = lambda raw, panel, verify: Source(raw, panel, verify)
        for k in panels:
            checks.answer(ROOT, k, Path("sources"))
    elif name in ("seal_sites", "seal_answers"):
        checks.make_seal(ROOT, name[5:], ORDER)
    elif name == "verify":
        for row in Path("frozen.sha256").read_text().splitlines():
            hashcode, filename = row.split()
            verify(filename, hashcode)
        print("All input files agree.")
    else:
        raise ValueError(name)


if __name__ == "__main__":
    phase(sys.argv[1], sys.argv[2:] or ORDER)
