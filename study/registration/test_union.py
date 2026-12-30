"""Check the actual post-forward intervention and its gradients, using artificial arrays only."""

import json, torch
import numpy as np
import paired_changes as c
import union_theorem as proof


def test():
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(72181)
    par = torch.Generator().manual_seed(2054)
    worst = 0.0
    diff = 0
    count = 0
    positives = 0
    zero = 0
    grad = 0

    def value(z, w, a, b, kind="union"):
        return c.objective(z, w, a, b, kind, par)

    for t in range(64):
        sh = (4, 1, 16, 16)
        x, y = torch.randn((2, *sh), dtype=torch.float64, generator=g, requires_grad=True).unbind(0)
        a, b = torch.rand((2, *sh), generator=g) < (0.10 if t % 3 == 0 else 0.50)
        if t == 0:
            a.fill_(True)
        if t == 1:
            b.fill_(True)
        if t == 2:
            a.fill_(False)
            b.fill_(False)
        if t == 3:
            b = a
        pi = c.assignment(b, par, block=4 if t % 2 else 0)
        assert torch.equal(b, c.reindex(b, pi))
        assert torch.equal(torch.arange(256).expand(4, -1), pi.sort(1).values)
        yy = c.reindex(y, pi)
        for kind in [
            "direct",
            "union_pos",
            "union",
            "union_noratio",
            "union_nolog",
            "union_shuffle",
            "union_local",
        ]:
            term = value(x, y, a, b, kind)
            grads = torch.autograd.grad(term, (x, y), retain_graph=True)
            assert all(v.isfinite().all() for v in (term, *grads))
            if kind in ("union", "union_noratio", "union_pos", "union_nolog"):
                symmetric = value(y, x, b, a, kind)
                assert abs(float((symmetric - term).detach())) < 1e-12
                # On a one-sided edit the original state of the other image is unobserved.
                for check in (grads[1][a & ~b], grads[0][b & ~a]):
                    assert (check == 0).all()
                    zero += check.numel()
            if kind in ("direct", "union_pos", "union"):
                changed = value(x, yy, a, b, kind)
                d = abs(float((term - changed).detach()))
                if kind == "union":
                    diff += int(d > 1e-9)
                    count += 1
                    continue
                dg = torch.autograd.grad(changed, (x, y), retain_graph=True)
                grad = max(grad, max(float((i - j).abs().max()) for i, j in zip(grads, dg)))
                assert d < 5.0e-7 and grad < 1.0e-12
                worst = max(worst, d)
        latent = torch.rand(sh, generator=g) < 0.2
        truth1, truth2 = a | latent, b | latent
        assert not ((~a & ~b) & (truth1 ^ truth2)).any()
        aligned = value((truth1.double() - 0.5) * 128, (truth2.double() - 0.5) * 128, a, b)
        constant = value(torch.ones_like(x) * 64, torch.ones_like(y) * 64, a, b)
        assert abs(float(aligned)) < 1e-10 and abs(float(constant)) < 1e-10
        wrong = (~a & ~b) & (truth1 ^ c.reindex(truth2, pi))
        positives += int(wrong.sum())
        assert torch.equal(wrong, (~a & ~b) & (latent ^ c.reindex(latent, pi)))
    assert positives > 100 and diff >= 56
    return dict(
        tests=count,
        loss_change=diff,
        protected_single_view_derivatives=zero,
        max_unary_delta=worst,
        max_unary_grad=grad,
        all_foreground_also_zero=True,
    )


if __name__ == "__main__":
    print(json.dumps(test(), sort_keys=True))
