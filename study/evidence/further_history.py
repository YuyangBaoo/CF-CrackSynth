"""Score all frozen fit families on previously seen transfers. Uses the same loop as frozen_history."""

import argparse
from frozen_history import main

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=["single", "labels", "mixcommon"])
    ap.add_argument("out")
    ap.add_argument("--inputs", default="exposed")
    ap.add_argument("--scratch", default="/dev/shm")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sources", default="01234")
    ap.add_argument("--targets", default="02341")
    ap.add_argument("--seeds", default="012")
    ap.add_argument("--arms", required=True)
    ap.add_argument("--region", default="")
    main(ap.parse_args())
