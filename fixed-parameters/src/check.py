"""Floating-point validation with the original complex gates, independent of proof."""

import numpy as np
import csv
from lesson import run, ergotropy, partial, kron, gate
from base import save, write, DATA


def entropy(rho):
    v = np.linalg.eigvalsh(rho)
    assert v.min() > 0
    return -v @ np.log(v)


def probs(rho, t):
    ket = np.array(
        [[1, 0, 0, 0], [0, 1, 1j, 0], [0, 1, -1j, 0], [0, 0, 0, 1]], complex
    ).T / np.array([1, np.sqrt(2), np.sqrt(2), 1])
    mat = kron(ket, np.eye(2))
    r = partial(rho, [t - 4, t - 2, t])
    p = (mat.conj().T @ r @ mat).diagonal().real.reshape(4, 2)
    x = np.array([[0, 1], [1, 0]])
    y = np.array([[0, -1j], [1j, 0]])
    proj = (np.eye(4) + kron(y, x)) / 2
    pplus = np.array(
        [np.trace(kron(proj, np.diag(b)) @ r).real for b in ([1.0, 0.0], [0.0, 1.0])]
    )
    return p, pplus


def tags(u, n):
    # propagate the effect in the original complex basis and diagonalise charge sectors
    m = np.diag([0.0, 1.0])
    g = gate(u, -1)
    for i in range(n):
        U = kron(np.eye(2**i), g)
        m = U @ kron(m, np.eye(2)) @ U.conj().T
    J = 0.75 * m[::2, ::2] + 0.25 * m[1::2, 1::2]
    charges = np.array([i.bit_count() for i in range(2**n)])
    vals = []
    wt = []
    for k in range(n + 1):
        ix = np.flatnonzero(charges == k)
        v = np.linalg.eigvalsh(J[np.ix_(ix, ix)])
        vals.extend(v)
        wt.extend([0.75 ** (n - k) * 0.25**k] * len(v))
    return np.array(vals), np.array(wt)


def main():
    err = {}
    cases = []

    def diff(k, v):
        err[k] = float(max(err.get(k, 0), np.max(np.abs(v))))

    with open(DATA / "measurement.csv") as f:
        ref = {int(r["t"]): r for r in csv.DictReader(f)}
    samples = [
        (0.9999, 0.5, 0.5),
        (1.0, 0.5, 0.5),
        (0.0, 0.5, 0.5),
        (0.93, 0.5, 0.5),
        (0.7, 0.5, 0.5),
        (0.45, 0.25, 0.22),
        (0.8, 0.32, 0.0),
        (0.99, 0.45, 0.47),
        (0.3, 0.1, 0.77),
    ]
    for t in range(3, 9):
        for u, a, f in samples + [(1 - 1 / (3 * ((t - 1) ** 2 // 4)), 0.5, 0.5)]:
            vals = {}
            evs = {}
            data = {}
            pr = {}
            w0 = {}
            info = {}
            for br in "CY":
                for j, rho in enumerate(run(t, br, u, a, 0, f * np.pi)):
                    r = partial(rho, range(t))
                    E, W = ergotropy(r)
                    vals[br, j] = W
                    data[br, j] = E
                    w0[br, j] = partial(rho, [0])
                    pr[br, j] = rho.diagonal().real
                    evs[br, j] = np.linalg.eigvalsh(r)
                    B = partial(rho, [t])
                    diff("thermal_tag", B - np.diag([0.75, 0.25]))
                    info[br, j] = entropy(r) + entropy(B) - entropy(rho)
                    if t >= 4:
                        diff(
                            "thermal_pair",
                            partial(rho, [t - 1, t]) - np.diag([9, 3, 3, 1]) / 16,
                        )
                    if j == 0 or br == "C":
                        diff("W_initial_C", W - 0.8)
                    if j == 1 and br == "Y" and u == 0.9999 and t >= 5:
                        p, pp = probs(rho, t)
                        q = np.array(
                            [
                                [float(ref[t][f"p{i}{k}_lo"]) for k in range(2)]
                                for i in range(4)
                            ]
                        )
                        diff("physical_measurement", p - q)
                        diff("product_YX", pp - (p[1] + (p[0] + p[3]) / 2))
                        diff(
                            "thermal_center",
                            w0[br, j][1, 1].real - 0.25 - 0.65 * (1 - u**2) / 2
                            if t in (5, 6)
                            else 0,
                        )
                diff("energy_change", data[br, 1] - data[br, 0])
                if t % 2 == 0:
                    diff("system_change_even", w0[br, 1] - w0[br, 0])
            for j in (0, 1):
                diff("same_snapshot", pr["C", j] - pr["Y", j])
            n = t - 2
            v, p = tags(u, n)
            L = 4 * a * (1 - a) * np.sin(np.pi * f) ** 2
            h = (1 - np.sqrt(np.maximum(0.0, 1 - 4 * L * v * (1 - v)))) / 2
            x = 26 * h
            spec = np.sort(
                (
                    p[:, None]
                    * np.stack(
                        [np.full_like(v, 3.0), np.full_like(v, 9.0), 1 + x, 27 - x],
                        axis=1,
                    )
                    / 40
                ).ravel()
            )
            diff("decoded_spectrum", spec - evs["Y", 1])
            diff("mean", p @ v - 0.25)
            R = (1 - u) * ((n + 1) ** 2 // 4)
            diff(
                "spectral_range",
                max(0.0, 0.25 * (1 - R) - min(v), max(v) - 0.25 * (1 + 3 * R)),
            )
            loss = 0.8 - vals["Y", 1]
            lo = p @ (np.minimum(x, 8) + np.minimum(x, 2)) / 40
            up = p @ (x + np.minimum(x, 2)) / 40
            T = np.array([[u * u, 0.75 * (1 - u)], [2 * u * (1 - u), u]])
            surv = np.linalg.matrix_power(T, n)[:, 0].sum()
            sls = 0.1875 * L * surv
            diff("moment", p @ (v * (1 - v)) - 0.1875 * surv)
            diff(
                "inequalities",
                max(0.0, lo - loss, loss - up, sls - lo, up - 1.5 * sls, up - 0.2125),
            )
            if L <= 144 / 169:
                diff("exact_L", loss - lo)
            if R <= 1 / 3 + 1e-12 and a == f == 0.5:
                diff("plateau", loss - 0.2125)
            cases.append(
                dict(
                    t=t,
                    u=u,
                    a=a,
                    theta_pi=f,
                    W=vals["Y", 1],
                    loss=loss,
                    I=info["Y", 1],
                    lower=lo,
                    upper=up,
                    eta_min=v.min(),
                    eta_max=v.max(),
                    R=R,
                )
            )
    # Counterfactual: b>0 sends excess occupation outside; the zero-flow premise fails.
    b = 0.2
    u = 0.9
    t = 6
    pre, post = run(t, "Y", u, 0.5, b)
    export = (
        ergotropy(partial(pre, range(t)))[0] - ergotropy(partial(post, range(t)))[0]
    )
    diff("b_positive_current", export - 0.65 * 0.5 * b * u ** (t - 2))
    assert export > 0.04
    assert max(err.values()) < 1e-10
    print(len(cases), err)
    write("small", cases)
    save("checks", dict(max_errors=err, pairs=len(cases), b_positive_current=export))


if __name__ == "__main__":
    main()
