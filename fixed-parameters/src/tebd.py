"""Real part of the thermally weighted operator. Based on round 2, charge-resolved real SVD."""

from collections import defaultdict
import numpy as np
from scipy.linalg import svd, qr
from base import EYE as I

DQ = (0, -1, 1, 0)


def supergate(U):
    u = U.reshape(2, 2, 2, 2)
    G = np.einsum("abcd,efgh->aebfcgdh", u, u.conj()).reshape(4, 4, 4, 4)
    return {
        (i, j): [
            (int(x), int(y), G[x, y, i, j]) for x, y in zip(*np.nonzero(G[:, :, i, j]))
        ]
        for i in range(4)
        for j in range(4)
    }


def product(vec):
    return {(0, i): np.array([[vec[i]]], float) for i in (0, 3)}


def layouts(dim, sign=1):
    """Slices indexed by (outer charge, physical index); grouped by inner charge."""
    d = defaultdict(dict)
    sizes = defaultdict(int)
    for charge, dl in sorted(dim.items()):
        for i, v in enumerate(DQ):
            k = charge + sign * v
            start = sizes[k]
            d[k][charge, i] = slice(start, start + dl)
            sizes[k] += dl
    return d, sizes


def leftdims(a):
    return {charge: m.shape[0] for (charge, i), m in a.items()}


def rightdims(a):
    return {charge + DQ[i]: m.shape[1] for (charge, i), m in a.items()}


def two(a, b, G, cap, tol):
    rows, nl = layouts(leftdims(a))
    cols, nr = layouts(rightdims(b), -1)
    M = {k: np.zeros((nl[k], nr[k]), float) for k in sorted(nl.keys() & nr.keys())}
    for (charge, i), x in a.items():
        mid = charge + DQ[i]
        for j, d in enumerate(DQ):
            y = b.get((mid, j))
            if y is None:
                continue
            r = mid + d
            xy = x @ y
            for u, v, coeff in G[i, j]:
                k = charge + DQ[u]
                M[k][rows[k][charge, u], cols[k][r, v]] += coeff * xy
    sv = {
        k: svd(x, full_matrices=False, check_finite=False, overwrite_a=True)
        for k, x in M.items()
    }
    del M
    s = np.concatenate([item[1] for item in sv.values()])
    cutoff = tol
    if len(s) > cap:
        cutoff = max(cutoff, np.partition(s, -cap)[-cap])
    # If there are equal singular values at the cutoff, allow the whole multiplet.
    a1 = {}
    b1 = {}
    lost = 0.0
    for k, (u, s, v) in sv.items():
        n = int(np.count_nonzero(s >= cutoff))
        lost += s[n:] @ s[n:]
        if n == 0:
            continue
        for key, sl in rows[k].items():
            a1[key] = u[sl, :n].copy()
        v = s[:n, None] * v[:n]
        for (r, j), sl in cols[k].items():
            b1[k, j] = v[:, sl].copy()
    return a1, b1, np.sqrt(lost)


def move_right(a, b):
    a1 = {}
    carry = {}
    for r in rightdims(a):
        keys = [k for k in a if k[0] + DQ[k[1]] == r]
        q, carry[r] = qr(
            np.concatenate([a[k] for k in keys], axis=0),
            mode="economic",
            check_finite=False,
        )
        h = 0
        for k in keys:
            a1[k] = q[h : h + len(a[k])].copy()
            h += len(a[k])
    return a1, {k: carry[k[0]] @ x for k, x in b.items()}


def move_left(a, b):
    b1 = {}
    carry = {}
    for charge in leftdims(b):
        keys = [k for k in b if k[0] == charge]
        q, r = qr(
            np.concatenate([b[k].T for k in keys], axis=0),
            mode="economic",
            check_finite=False,
        )
        carry[charge] = r.T
        h = 0
        for k in keys:
            b1[k] = q[h : h + b[k].shape[1]].T.copy()
            h += b[k].shape[1]
    return {
        k: x @ carry[k[0] + DQ[k[1]]] for k, x in a.items() if k[0] + DQ[k[1]] in carry
    }, b1


def contract0(a, vec=I):
    return vec[0] * a[0, 0] + vec[3] * a[0, 3]
