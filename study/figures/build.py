"""Regenerate the nine study figures from the archives and provider inputs."""

import importlib
import sys

TITLES = [
    "workflow",
    "correspondence",
    "transfer",
    "effects",
    "original",
    "padding",
    "cases",
    "screen",
    "review",
]


def run():
    if not __debug__:
        raise RuntimeError("Keep Python assertions enabled.")
    seq = [int(x) for x in sys.argv[1:]] or range(1, 10)
    for i in seq:
        assert 1 <= i <= 9
        importlib.import_module(TITLES[i - 1] + "_plot").draw()


if __name__ == "__main__":
    run()
