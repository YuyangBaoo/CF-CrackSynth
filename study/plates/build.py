"""Rebuild one figure or a sequence. Provider files are described in README.md."""
from graphic import *
import importlib
import argparse
actions = ["screen", "draw", "compare", "figure", "figure", "figure"]

def build(names, *, score_diagnostic=False):
    verify(DRAWDIR, DRAWDIR / "SHA256SUMS")
    for k in names:
        assert 1 <= k <= 6
        name = "workflow" if k == 2 and not score_diagnostic else "plate" + str(k)
        module = importlib.import_module(name)
        getattr(module, actions[k - 1])()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-diagnostic", action="store_true",
                        help="Use the earlier score-only figure for no. 2.")
    parser.add_argument("figures", nargs="*", type=int)
    args = parser.parse_args()
    build(args.figures or range(1, 7), score_diagnostic=args.score_diagnostic)
