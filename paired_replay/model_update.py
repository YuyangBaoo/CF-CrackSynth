"""First-draw extension for the published point_checks sources.

Use with the original versioned code, prepared RGB image batch, raw priors,
locations, replies, count-128 grid, decoder and update states. The numerical
replay does not import this optional module. The kernels are formatted extracts
of the evaluation implementation. This file carries no checkpoint or key.
"""

from collections import defaultdict
from types import SimpleNamespace

# Preserve the original variable bindings in the four inference kernels.
import numpy as np
import torch
from point_checks import decoder_maps, prediction, sam_train
from point_checks import route_maps as rm
from point_checks.audit import quantize
from point_checks.context_bank import planes
from point_checks.network import distances, look, pool, signs


def bucket(model, decoder, feat, first, loc, y, g):
    # SAM receives only true prompts. Batch equal lengths together (no padding).
    bins = defaultdict(list)
    for i, (l, t, u) in enumerate(zip(loc, y, g, strict=True)):
        r = u.ravel()[l.cell].astype("int64")
        assert np.all((r >= 0) & (r < 128))
        for a in range(8):
            take = (r % 8) != a
            assert take.any()
            bins[int(take.sum())].append((i, a, l.cell[take], t[take]))
    output = first.new_zeros((len(loc), 8, 256, 256))
    for n, items in bins.items():  # noqa: PERF102  preserve archived inference kernel
        for b in range(0, len(items), 24):
            ix, mask, c, lab = zip(*items[b : b + 24])
            tensor = lambda x: torch.as_tensor(np.asarray(x), device=first.device)
            a = tensor(ix)
            q = tensor(mask)
            prompts = sam_train.inputs(model, first[a], tensor(c), tensor(lab))
            out = sam_train.decode(decoder, [v.index_select(0, a) for v in feat], prompts)
            output[a, q] = out
    return output


def variable(net, f, raw, packed, g):
    # The only mathematical change from rm.correct: use the actual stratum of
    # each Bernoulli reply instead of the index of a single fixed reply.
    gr = torch.as_tensor(np.asarray(g, dtype="int64"), device=f.device).flatten(1) % 128
    n, K = packed.cell.shape
    gid = gr.gather(1, packed.cell.clamp_min(0))
    result = {nm: f.new_zeros(n, 65536) for nm in net}
    keys = look(f, packed.cell)
    values = signs(packed.y)
    for b in range(8):
        a = planes(raw[:, b])
        selected = (gid % 8 == b) & packed.valid
        new = torch.cat((keys, look(a, packed.cell), selected[:, :, None]), dim=-1)
        member = gr % 8 == b
        count = int(member.sum(1).max())
        pos = member.float().topk(count, dim=1).indices
        for sl in rm.seq(count, max(256, 800000 // (n * K))):
            q = pos[:, sl]
            row = torch.cat((look(f, q), look(a, q), torch.ones_like(q[..., None])), dim=-1)
            other = gid[:, None, :] != gr.gather(1, q)[:, :, None]
            dv = distances(q, packed.cell)
            for key, model in net.items():
                active = packed.valid if key == "return" else packed.valid & (~selected)
                w = model.weights(row, new, dv, active) * other[..., None]
                score = model.final(row, pool(w, values))
                result[key].scatter_add_(1, q, score * member.gather(1, q))
    items = {nm: u.view(n, 256, 256) for nm, u in result.items()}
    items["eight"] = rm.gather(raw, gr % 8)
    return items


def context(en, dec, feat, prior, loc, y, groups):
    first = torch.as_tensor(prior.astype("float32").mean(1), device="cuda")
    raw = bucket(en.model, dec, feat, first, loc, y, groups)
    return raw, prediction.pack(loc, y, "cuda")


def official(en, dec, prior, loc, y):
    x = decoder_maps.Decoders.apply(
        SimpleNamespace(model=en), dec, prior.astype("float32").mean(1), [l.cell for l in loc], y
    )
    return quantize(x)


@torch.inference_mode()
def predict_draw(en, dec, hd, rgb, prior, loc, ans, groups):
    """Input from the published release. A batch holds at most four RGB photographs.
    en is detectors.sam(checkpoint). dec is sam_train.load_state on the corresponding
    mask decoder. hd is a dict containing the return and omit states from
    context_fit.restore plus drop pointing to the same object as return.
    loc, ans are the checks.get output for both-128-0 and groups is the matching
    count-128-0 quota grid. Use the original integer layout, before taking the
    remainder modulo eight. The two draws share the photograph but only the
    both-128-0 replies enter this function.
    """
    assert 1 <= len(loc) <= 4
    assert set(hd) == {"return", "drop", "omit"} and hd["drop"] is hd["return"]
    feat = rm.embed(en, rgb)
    f = prediction.prepare_features(rgb, prior, "cuda")
    raw, c = context(en, dec, feat, prior, loc, ans, groups)
    out = variable(hd, f, raw, c, groups)
    out = {m: quantize(v.cpu().numpy()) for m, v in out.items()}
    out["all"] = official(en, dec, prior, loc, ans)
    return out
