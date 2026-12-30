"""Rebuild one figure or a sequence. Provider files are described in README.md."""
from graphic import *
import importlib
actions = ["screen", "draw", "compare", "figure", "figure", "figure"]

def build(names):
    verify(DRAWDIR, DRAWDIR / "SHA256SUMS")
    for k in names:
        assert 1 <= k <= 6
        module = importlib.import_module("plate" + str(k))
        getattr(module, actions[k - 1])()

if __name__ == "__main__":
    build([int(t) for t in sys.argv[1:]] or range(1,7))
