"""Check the hidden-survey error and second-moment identity using exact fractions.
No independence assumption on reference labels or feature similarity.
Both false positives and true positives may change when the sampled set changes.
"""

from fractions import Fraction as F
from itertools import combinations, product
from math import prod


def enumerate_design(y, pi, f):
    N = len(y)
    risk = var = single = mean = obs = F()
    for query in product([0, 1], repeat=N):
        Q = frozenset(i for i, b in enumerate(query) if b)
        T = frozenset(range(N)) - Q
        weight = prod(p if t else 1 - p for p, t in zip(pi, query))

        def residual(i, S):
            truth, aux = f(i, S, y)
            return truth - aux

        true = sum(f(i, Q, y)[0] for i in T)
        aux = sum(f(i, Q, y)[1] for i in T)
        r = {i: residual(i, Q - {i}) for i in Q}
        inv = [(1 - p) / p for p in pi]
        value = aux + sum(inv[i] * r[i] for i in Q)
        diagonal = sum((1 - pi[i]) * r[i] ** 2 / pi[i] ** 2 for i in Q)
        double = 0
        for i, j in combinations(sorted(Q), 2):
            R = Q - {i, j}
            di = r[i] - residual(i, R)
            dj = r[j] - residual(j, R)
            double += 2 * inv[i] * inv[j] * di * dj
        obs += weight * true
        mean += weight * (value - true)
        risk += weight * (value - true) ** 2
        var += weight * (diagonal + double)
        single += weight * diagonal
    assert obs.denominator > 0 and mean == 0 and var == risk
    return dict(
        expectation=obs,
        bias=mean,
        mse=risk,
        variance_estimate=var,
        diagonal_expectation=single,
        reciprocal_term=risk - single,
    )


def nearest(i, S, y):
    # 1D example of a coupled point corrector with a frozen field
    base = F(1 if i % 3 == 0 else 0)
    a = min([abs(i - j) for j in S if y[j]] + [7])
    b = min([abs(i - j) for j in S if not y[j]] + [7])
    s = F(b + 1, a + b + 2)
    mask = int(s >= F(1, 2))
    return (mask - base) * y[i], (mask - base) * s


def kernel(i, S, y):
    score = sum((2 * y[j] - 1) * F(1, 1 + abs(i - j)) for j in S)
    q = F(1, 2) + F(1, 3) * score / (1 + abs(score))
    return y[i] * int(score < 0), q * int(score < 0)


def compared(i, S, y):
    # A positive check expands one decision and contracts its comparator.
    # The retrieved signed area can consequently have negative pair products.
    s = int((i ^ 1) in S)
    return ((-1) ** i) * s * y[i], F()


def constant(i, S, y):
    return int(i % 2 == 0) * y[i], F(i % 3, 4)


def brute():
    out = []
    for n in range(2, 7):
        pis = [F(1, 4), F(3, 7), F(1, 3), F(1, 2), F(2, 5), F(3, 8)][:n]
        for j, y in enumerate(
            [
                (0,) * n,
                (1,) * n,
                tuple(i % 2 for i in range(n)),
                tuple(1 if i == 1 else 0 for i in range(n)),
                tuple(int(i % 3 != 0) for i in range(n)),
            ]
        ):
            for name, model in [
                ("constant", constant),
                ("nearest", nearest),
                ("kernel", kernel),
                ("comparison", compared),
            ]:
                w = enumerate_design(y, pis, model)
                if name == "constant":
                    assert w["reciprocal_term"] == 0
                out.append(
                    dict(
                        n=n,
                        y=y,
                        case=j,
                        method=name,
                        p=[str(v) for v in pis],
                        **{k: str(v) for k, v in w.items()},
                    )
                )
    pos = sum(F(r["reciprocal_term"]) > 0 for r in out)
    neg = sum(F(r["reciprocal_term"]) < 0 for r in out)
    assert pos and neg
    print(
        len(out),
        "cases,",
        sum(2 ** r["n"] for r in out),
        "assignments,",
        pos,
        "positive reciprocal terms,",
        neg,
        "negative reciprocal terms",
    )
    return out


if __name__ == "__main__":
    brute()
