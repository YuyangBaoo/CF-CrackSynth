"""Exact design check for two coupled images with repeated cells and asymmetric replies.

Run with the standard library. All products are rational. No survey labels or weights
are read. The two photos calibrate each other. Second moments are checked per image.
"""
from fractions import Fraction as Q
from itertools import product

N = 6
PROB = [Q(1,4),Q(2,5),Q(2,3),Q(1,7),Q(1,2),Q(4,5)]
Y = [1,0,1,1,1,0]
CELL = [0,0,1,0,1,1]


def h(i, j, arm):
    return (1 + (i + 2*j + 3*arm) % 3) * (1 if CELL[i] == CELL[j] else -1)


def mark(i, selected, arm):
    # Outcomes and marks of other coordinates may depend on whether i is sampled.
    local = {j for j in selected if i//3==j//3}
    peer = selected - local
    response = sum(h(i,j,arm) * (2*Y[j]-1) for j in local)
    cutoff = (len(peer)+sum(Y[j] for j in peer)+arm) % 3 - 1
    return int(response + int(i in local)*(1+arm) >= cutoff)


def miss(i,selected,arm):
    return 1-mark(i,selected,arm)


def exact():
    result = {}
    across = Q(0)
    interaction = Q(0)
    shared = Q(0)
    for bits in product([0,1],repeat=N):
        selected = {i for i,b in enumerate(bits) if b}
        prob = Q(1)
        for p,b in zip(PROB,bits):
            prob *= p if b else 1-p
        err = []
        for photo in (0,1):
            sites = {j for j in range(N) if j//3==photo}
            obs = sites & selected
            held = sites-obs
            pos = {j for j in obs if Y[j]}
            w = {i:(1-PROB[i])/PROB[i] for i in obs}
            a,b,c = [],[],[]
            for arm in (0,1):
                target = sum(Y[i]*miss(i,selected,arm) for i in held)
                estimate = sum(w[i]*miss(i,selected-{i},arm) for i in pos)
                dense = sum(w[i]*Y[i]*miss(i,selected-{i},arm) for i in obs)
                assert estimate == dense
                delta = estimate-target
                full = sum((Q(int(i in obs))/PROB[i]-1)*Y[i]*miss(i,selected-{i},arm) for i in sites)
                assert delta==full
                diag = sum(w[i]/PROB[i]*miss(i,selected-{i},arm) for i in pos)
                def d(i,j):
                    return miss(i,selected-{i},arm)-miss(i,selected-{i,j},arm)
                cross = sum(w[i]*w[j]*d(i,j)*d(j,i) for i in pos for j in pos if i!=j)
                interaction += prob*abs(cross)
                for key,value in (("bias",delta),("MSE error",delta**2-diag-cross)):
                    key = (photo,arm,key)
                    result[key] = result.get(key,0) + prob*value
                a.append(delta)
                b.append(sum(mark(i,selected,arm) for i in held))
                c.append(sum(mark(i,selected,arm)*(1-Y[i]) for i in held))
            err.append(a[1])
            diff = b[1]-b[0]+sum(w[i]*(miss(i,selected-{i},1)-miss(i,selected-{i},0)) for i in pos)
            assert diff-(c[1]-c[0]) == a[1]-a[0]
            shared += prob*(diff-(c[1]-c[0]))
        across += prob*err[0]*err[1]
    assert interaction>0 and shared==0
    assert all(v==0 for v in result.values())
    print("64 samples, four signed biases and four per-image MSE errors exactly zero")
    print("paired false-area difference bias",shared,"cross-image error product",across)
    return across


if __name__=="__main__":
    exact()
