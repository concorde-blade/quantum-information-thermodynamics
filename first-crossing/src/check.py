"""Test using original complex gates in the computational basis.
No path decoding, two-by-two transfer matrix or small-loss approximation is used
in direct(). A second, decoded spectral calculation is compared afterwards.
"""

import json
from collections import Counter, defaultdict
from math import pi, sqrt, log
import numpy as np
from model import (
    DATA,
    F,
    save,
    occupation,
    category,
    constants,
    tag_blocks,
    spectrum,
    cold,
    flat_gap,
)


def kron(*v):
    z = np.array(1.0)
    for a in v:
        z = np.kron(z, a)
    return z


def g(v, last):
    c = sqrt(1 - v)
    s = -1j * sqrt(v)
    return np.array([[1, 0, 0, 0], [0, c, s, 0], [0, s, c, 0], [0, 0, 0, last]])


def circuit(m, a, theta, u, branch):
    n = m + 1
    U = kron(g(a, 1), np.eye(1 << (n - 2)))
    phases = [0, 1, 1, 2] if branch == "C" else [0, -1, -1, 0]
    P = np.diag(np.exp(1j * theta * np.array(phases)))
    U = kron(np.eye(2), P, np.eye(1 << (n - 3))) @ U
    for t in range(3, m + 1):
        k = 1 - t % 2
        G = kron(
            np.eye(1 << k), *([g(u, -1)] * ((n - k) // 2)), np.eye(1 << ((n - k) % 2))
        )
        if t == m:
            pre = U
        U = G @ U
    return pre, U


def entropy(z):
    assert z.min() > -1e-12
    z = z[z > 0]
    return -z @ np.log(z)


def direct(m, p, q, Us):
    init = kron([1 - p, p], *([[1 - q, q]] * m))
    e = occupation(m)
    es = np.sort(e)
    out = []
    N = 1 << m
    for U in Us:
        rho = (U * init) @ U.conj().T
        T = rho.reshape(N, 2, N, 2)
        B = T.trace(axis1=0, axis2=2)
        R = T.trace(axis1=1, axis2=3)
        ev = np.linalg.eigvalsh(R)
        E = e @ R.diagonal().real
        W = E - es @ ev[::-1]
        MI = entropy(ev) + entropy(np.linalg.eigvalsh(B)) - entropy(init)
        S0 = rho.reshape(2, N, 2, N).trace(axis1=1, axis2=3)
        en = np.bincount(e, weights=R.diagonal().real)
        out.append((W, MI, ev, E, B, S0, rho.diagonal().real, en))
    return out


def main():
    errors = defaultdict(float)
    counts = Counter()
    rows = []
    seed = 47713
    rng = np.random.default_rng(seed)

    def diff(k, x):
        errors[k] = max(errors[k], float(np.max(np.abs(x))))

    def positive(k, x):
        diff(k, min(0.0, x))

    for m in range(3, 8):
        gates = [
            (0.5, 0.5, 1.0),
            (0.5, 0.5, 0.9999),
            (0.5, 0.5, 0.025),
            (0.5, 0.5, 0.0),
            (0.5, 0.055, 0.75),
            (0.23, 0.34, 0.42),
            (0.91, 0.41, 0.88),
            (0.0, 0.5, 0.7),
        ]
        gates += list(rng.random((3, 3)))
        for a, frac, u in gates:
            th = frac * pi
            L = 4 * a * (1 - a) * np.sin(th) ** 2
            yc = circuit(m, a, th, u, "Y")
            cc = circuit(m, a, th, u, "C")
            for q in [0.125, 0.25, 0.4, 0.5, 0.75]:
                pc = q * q / (q * q + (1 - q) ** 2)
                ps = [
                    0.0,
                    0.009,
                    0.05,
                    pc,
                    q,
                    0.42,
                    0.5,
                    0.51,
                    0.62,
                    0.75,
                    0.9,
                    1 - pc,
                    0.97,
                    0.999,
                    1.0,
                ]
                tags = tag_blocks(q, u, m - 2)
                for p in sorted(set(round(x, 15) for x in ps)):
                    cat = category(p, q)
                    counts[cat] += 1
                    pre, post = direct(m, p, q, yc)
                    (ctrl,) = direct(m, p, q, [cc[1]])
                    w0, I0, e0, E0, b0, s0, diag0, en0 = pre
                    wt, mi, ev, E, b, s, diag, en = post
                    loss = w0 - wt
                    diff("pre_MI", I0)
                    diff("control_MI", ctrl[1])
                    diff("control_loss", ctrl[0] - w0)
                    diff("diagonal_match", diag - ctrl[6])
                    diff("thermal_B", b - np.diag([1 - q, q]))
                    diff("mean_E", E - E0)
                    diff("energy_shells", en - en0)
                    if not m % 2:
                        diff("system_even", s - s0)
                    exact, i2, xlo, xhi = spectrum(p, q, m, L, tags)
                    diff("spectrum", ev - exact)
                    diff("MI", mi - i2)
                    positive("majorization", loss)
                    lower = upper = sharp = ""
                    if cat in (
                        "passive",
                        "trivial",
                        "mirror_passive",
                        "mirror_trivial",
                    ):
                        diff("passive_or_trivial", loss)
                    if cat in ("flip", "activated", "mirror_flip", "mirror_activated"):
                        lower, upper, _, _, sharp = constants(p, q)
                        positive("L", loss - xlo)
                        positive("U", xhi - loss)
                        positive("c_minus", loss - lower * mi)
                        positive("c_plus", upper * mi - loss)
                        if cat == "flip":
                            diff("flip_passivity", w0 - (2 * p - 1))
                        if cat == "activated":
                            assert w0 > 2 * p - 1 + 1e-11
                    if p == 0.9 and q == 0.25:
                        positive("special_lower", loss - 2 / log(27) * mi)
                        positive(
                            "special_upper",
                            15 / (27 * log(27) - 28 * log(14)) * mi - loss,
                        )
                        c_rank = 79 / (6 * F(27, 11 / 3) + 3 * F(27, 13))
                        positive("rank_upper", c_rank * mi - loss)
                        if m == 3:
                            c_three = 34 / (3 * F(27, 13 / 3) + F(27, 13))
                            positive("three_upper", c_three * mi - loss)
                    if m == 4 and q < 0.5 and (cat == "cold" or p == 0.0):
                        diff("cold_exact", loss - cold(p, q, u, L))
                    if q == 0.5 and a == 0.5 and frac == 0.5 and u == 1.0:
                        diff("flat_temperature", loss - flat_gap(m, p))
                    rows.append(
                        dict(
                            m=m,
                            q=q,
                            p=p,
                            zone=cat,
                            a=a,
                            theta_pi=frac,
                            u=u,
                            pre_W=w0,
                            post_W=wt,
                            loss=loss,
                            I=mi,
                            ratio=loss / mi if mi > 1e-10 else "",
                            c_minus=lower,
                            c_plus=upper,
                            sharp_test=sharp,
                        )
                    )
        print(
            "physical matrix tests through m =",
            m,
            len(rows),
            max(errors.values()),
            flush=True,
        )
    assert max(errors.values()) < 2e-10, errors
    save("circuits", rows)
    report = dict(
        count=len(rows), seed=seed, zones=dict(counts), max_abs_errors=dict(errors)
    )
    print(report)
    (DATA / "checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
