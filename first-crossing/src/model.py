"""First-crossing spectrum, analytic constants and the four-site cold formula.
All energies are in gap units, all logarithms in nats. No circuit simulation here.
"""

from math import log, log1p, sqrt, ceil, comb
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATA.mkdir(exist_ok=True)


def save(name, rows):
    with (DATA / f"{name}.csv").open("w", newline="") as fh:
        fw = csv.DictWriter(fh, fieldnames=rows[0].keys(), lineterminator="\n")
        fw.writeheader()
        fw.writerows(rows)


def occupation(n):
    return np.array([i.bit_count() for i in range(1 << n)])


def xlogx(x):
    return x * log(x) if x > 0 else 0.0


def F(z, x):
    # z ln z - (z-x) ln(z-x) - (1+x) ln(1+x)
    return x * log(z) - (z - x) * log1p(-x / z) - (1 + x) * log1p(x)


def category(p, q):
    if q == 0.5:
        return "trivial" if p == q else "infinite_T"
    if q > 0.5:
        return "mirror_" + category(1 - p, 1 - q)
    if p == q:
        return "trivial"
    if p in (0, 1):
        return "pure"
    pc = q * q / (q * q + (1 - q) ** 2)
    if p < pc - 1e-14:
        return "cold"
    if p <= 0.5:
        return "passive"
    if p <= 1 - pc + 1e-14:
        return "flip"
    return "activated"


def band_radius(z, r):
    nlog = log(z) / log(r)
    return round(nlog) - 1 if abs(nlog - round(nlog)) < 1e-12 else ceil(nlog) - 1


def constants(p, q):
    if q > 0.5:
        p, q = 1 - p, 1 - q
    r = (1 - q) / q
    z = r * p / (1 - p)
    d = (z - 1) / 2
    assert 0 < q < 0.5 and 0.5 < p < 1
    if z <= r**3 * (1 + 1e-12):
        lo = hi = sqrt(z / r)
    else:
        lo, hi = r, z / r**2
    a = min(lo - 1, z - hi)
    b = min(r * lo - 1, z - r * hi)
    assert a > 0 and b > 0
    radius = band_radius(z, r)
    lower = (min(a, d) + min(b, d)) / (d * log(z))
    upper = 2 * radius * d / F(z, d)
    sharp = False
    if z <= r**3 * (1 + 1e-12):
        h = z - max(r, z / r)
        k = min(r, z / r) - 1
        pts = set([min(d, h), min(d, k), d])
        upper = min(upper, max((min(h, x) + min(k, x)) / F(z, x) for x in pts))
        x = (z - sqrt(z)) / (1 + sqrt(z))
        g = log(z)
        if 2 * F(z, x) <= g * (min(a, b) + x) and 2 * F(z, d) <= g * (a + b):
            lower = 2 / g
            sharp = True
    return lower, upper, a, b, sharp


def tag_blocks(q, u, n):
    """Construct the propagated tag projection in a REAL gauge, not via full brickwork."""
    c, s = sqrt(1 - u), sqrt(u)
    G = np.array([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0], [0, 0, 0, -1.0]])
    K = np.diag([0.0, 1.0])
    for i in range(n):
        V = np.kron(np.eye(1 << i), G)
        K = V @ np.kron(K, np.eye(2)) @ V.T
    M = (1 - q) * K[::2, ::2] + q * K[1::2, 1::2]
    en = occupation(n)
    assert np.max(np.abs(M[en[:, None] != en])) < 1e-13
    out = []
    for k in range(n + 1):
        ii = np.where(en == k)[0]
        vals = np.linalg.eigvalsh(M[np.ix_(ii, ii)])
        assert vals.min() > -1e-12 and vals.max() < 1 + 1e-12
        out.append(np.clip(vals, 0, 1))
    return out


def spectrum(p, q, m, L, tags):
    """Return post-crossing spectrum, mi and the expectation bounds."""
    g0, g1 = (1 - p) / (1 - q), p / q
    D, A = max(g0, g1), min(g0, g1)
    s = q * (1 - q)
    n = m - 2
    mi = 0.0
    eig = []
    lo = hi = 0.0
    ishot = (q < 0.5 and 0.5 < p < 1) or (q > 0.5 and 0 < p < 0.5)
    if ishot:
        pp, qq = (p, q) if q < 0.5 else (1 - p, 1 - q)
        z = D / A
        r = (1 - qq) / qq
        _, _, a, b, _ = constants(pp, qq)
    for j, vs in enumerate(tags):
        w = q**j * (1 - q) ** (n - j) * s
        for eta in vs:
            h = (
                2
                * L
                * eta
                * (1 - eta)
                / (1 + sqrt(max(0, (1 - L) + L * (1 - 2 * eta) ** 2)))
            )
            d = (D - A) * h
            eig.extend(w * np.array([(1 - q) / q * g0, D - d, A + d, q / (1 - q) * g1]))
            mi += w * (xlogx(D) + xlogx(A) - xlogx(D - d) - xlogx(A + d))
            if ishot:
                x = d / A
                lo += w * A * (min(x, a) + min(x, b))
                if z <= r**3 * (1 + 1e-12):
                    hi += (
                        w * A * (min(x, z - max(r, z / r)) + min(x, min(r, z / r) - 1))
                    )
                else:
                    hi += 2 * band_radius(z, r) * w * d
    return np.sort(eig), mi, lo, hi


def cold(p, q, u, L):
    r = (1 - q) / q
    A = p / q
    D = (1 - p) / (1 - q)

    def delta(x):
        return (
            (D - A)
            * 2
            * L
            * x
            * (1 - x)
            / (1 + sqrt(max(0, (1 - L) + L * (1 - 2 * x) ** 2)))
        )

    w1 = q * (1 - q) ** 3
    w3 = q**3 * (1 - q)
    return w1 * min(delta(q * u * u), D / r - A) + w3 * min(
        delta((1 - q) * u * u), D - r * A
    )


def flat_gap(m, p):
    """Half-occupation (infinite-temperature) example for a fully tagged perfect swap."""
    N = 2**m
    d = 2 * abs(2 * p - 1)
    answer = 0
    offset = 0
    for k in range(m + 1):
        top = offset + comb(m, k)
        count = max(0, min(top, N // 2) - max(offset, N // 4))
        answer += count * (m - 2 * k)
        offset = top
    return d * (answer / (2 * N))
