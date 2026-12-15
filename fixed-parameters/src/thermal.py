"""Rigorous angular interpolation of the system occupation. No peak filter."""

from fractions import Fraction as Fr
from math import cos, pi, factorial
from concurrent.futures import ProcessPoolExecutor
import csv
import sys
import os
from base import CASES, save, write, DATA
from audit import verify, S, selftest

N = 32
B = Fr("0.01101")
EPS = Fr("1e-13")


def cheb(d):
    x = 2 * d / B - 1
    v, w = 1, x
    for k in range(1, N):
        v, w = w, 2 * x * w - v
    return w


def node(j):
    # Float proposes a location, polynomial signs certify the bracket.
    d = Fr(round(float(B) * (1 - cos((2 * j + 1) * pi / (2 * N))) * 5e14), 10**15)
    assert EPS < d < B - EPS and cheb(d - EPS) * cheb(d + EPS) < 0
    c = d - d**3 / 6 + d**5 / 120 - d**7 / 5040
    assert B**9 / factorial(9) < EPS / 10 and 0 < c < B
    return d, 1 - c * c


def run(j):
    if j == -1:
        return verify("Z9999", 80)
    name = "C%02d" % j
    CASES[name] = (Fr(1, 2), Fr(0), Fr(1, 2), node(j)[1])
    return verify(name, 48)


def generate():
    selftest()
    with ProcessPoolExecutor(max_workers=int(os.environ.get("JOBS", "3"))) as pool:
        h, *samples = list(pool.map(run, range(-1, N)))
    write("integer_history", h)
    write("node_histories", [r for rows in samples for r in rows])


def read(name):
    with open(DATA / (name + ".csv")) as f:
        return list(csv.DictReader(f))


def bound(r):
    assert int(r["scale"]) == S and int(r["replacements"]) == int(r["t"]) ** 2
    return Fr(
        abs(int(r["w0_units"])) + int(r["budget_units"]) + int(r["readout_units"]), S
    )


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "full":
        generate()
    d = [node(j)[0] for j in range(N)]
    assert all(x + EPS < y - EPS for x, y in zip(d, d[1:]))
    assert B - B**3 / 6 > Fr(".011")
    h = read("integer_history")
    samples = read("node_histories")
    assert len(samples) == 80 * N and len(h) == 80
    rec = []
    E = 2 * (3276 * B / 4) ** N / factorial(N)
    assert E < Fr("2.78e-5") and 3276 * 2 * EPS < Fr("1e-9")
    for t in range(5, 81):
        sub = samples[t - 1 :: 80]
        assert all(
            r["case"] == "C%02d" % j and int(r["t"]) == t for j, r in enumerate(sub)
        )
        center = bound(h[t - 1])
        top = max(map(bound, sub))
        wide = 8 * (top + Fr("1e-9")) + E
        assert center < Fr(".0001") and wide < Fr(".000997")
        rec.append(
            dict(
                t=t,
                center_upper=str(center),
                node_upper=str(top),
                uniform_upper=str(wide),
            )
        )
    write("thermal", rec)
    z = {
        k: max(Fr(r[k]) for r in rec)
        for k in ["center_upper", "node_upper", "uniform_upper"]
    }
    print({k: float(v) for k, v in z.items()})
    save(
        "thermal_summary",
        dict(
            nodes=N,
            B=str(B),
            root_tol=str(EPS),
            remainder=str(E),
            **{k: str(v) for k, v in z.items()},
        ),
    )


if __name__ == "__main__":
    main()
