"""Only numerical responses, omission and overlap statistics for the historical CFD carrier.
The illustrative outputs use the source network before any adaptation to the carrier.
"""

import torch, numpy as np, json
from pathlib import Path
import contexts as q, anchors, paired_changes as c, material as m


def run():
    anchors.setup(0)
    hist = json.loads(Path("history/fit/23_0_union.json").read_bytes())
    state = q.start("crackls315", 0)
    assert anchors.state_hash(state) == hist["anchor"]
    with np.load("historic_display.npz") as z:
        rgb = z["old_image"]
        y = z["old_ref"]
        g = z["injected"]
        msk = z["known"][:, :, 0]
        slots = z["slots"]
    net = m.model()
    net.load_state_dict(state)
    net.cuda().eval()
    clean = rgb.transpose(2, 0, 1)[None]
    imgs = np.ascontiguousarray(np.concatenate([clean, g.reshape(-1, 3, 256, 256)]))
    pixels = c.from_uint(imgs, "hybrid")
    with torch.no_grad():
        z = torch.cat([net(a.float().div(255)) for a in pixels.split(8)])[:, 0].cpu().numpy()
    rgbmean = imgs.astype("f4").mean(1)
    change = (rgbmean[:1] - rgbmean[1:]).reshape(msk.shape)
    assert (change >= 0).all()
    v = z[1:].reshape(msk.shape)
    print("logit span", z.min(), z.max(), "source mask count", y.sum(), "slots", len(slots))
    with Path("carrier_maps.npz").open("xb") as f:
        np.savez_compressed(f, base=z[0], responses=v, drop=change, slots=slots)
    print("done")


if __name__ == "__main__":
    run()
