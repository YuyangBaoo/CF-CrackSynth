"""First-view audit, validation gate and matched-state manifest for a fixed implementation."""

from pathlib import Path
import json, sys
import numpy as np
import screen_loss


def run(f, details, mode="pilot"):
    r = Path(f)
    z = screen_loss.check(r, "one_conf,one_direct")
    g = z["gates"]["one_conf"]
    ok = (
        all(g["diag_full"][t] >= -0.50 for t in ("r1", "ap"))
        and g["one_direct"]["r1"] > 1
        and g["one_direct"]["ap"] > 0
    )
    pair = {}
    for i in range(5):
        names = ("one_conf", "one_direct")
        rows = [json.loads((Path(details) / "fit" / f"{i}_0_{a}.json").read_bytes()) for a in names]
        for key in (
            "source",
            "view",
            "target",
            "base",
            "seed",
            "anchor",
            "production",
            "source_digest",
            "carrier_digest",
        ):
            assert rows[0][key] == rows[1][key]
        h = rows[0]["production"]
        assert h["audit"]["first_grid"] == h["inputs"]
        pair[str(i)] = dict(
            first=h["inputs"], targets=h["targets"], state=[a["state"] for a in rows]
        )
        for a, m in zip(names, rows):
            assert m["state"] == json.loads((r / f"{i}_0_{a}.json").read_bytes())["state"]
    return dict(first=pair, statistics=z, go=bool(ok))


if __name__ == "__main__":
    x = run(*sys.argv[1:3])
    with Path(sys.argv[3]).open("x") as f:
        json.dump(x, f, indent=1, allow_nan=False)
    print("expand", x["go"])
    print({k: v for k, v in x["statistics"]["means"].items() if k.startswith("one_")})
    print(x["statistics"]["gates"]["one_conf"])
