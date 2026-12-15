"""A posteriori *integer* verification of selected complete histories.

Floating QR/SVD merely propose local tensors.  The accepted object is a string
of dyadic tensors.  We check every elementary replacement against the exact
product rule, without using an error estimate for a BLAS or LAPACK routine.
"""

from math import isqrt
from fractions import Fraction as Fr
import numpy as np
from base import CASES, G, write
from tebd import DQ, two, move_right, move_left, supergate, product, rightdims, leftdims

B = 1 << 26
S = B * B
MAX = 9 * S // 8
II = np.array([isqrt(3 * S * S // 4), 0, 0, S // 2], dtype=np.int64)
ZZ = np.array([-S // 2, 0, 0, II[0]], dtype=np.int64)


def up(n):
    m = isqrt(n)
    return m + int(m * m < n)


def split(a):
    assert a.dtype == np.int64 and a.min() >= -MAX and a.max() <= MAX
    return a >> 26, a & (B - 1)


def mul(a, b):
    # Exact floor(A B / S); signed arithmetic right shift = floor division.
    # Each inner length <=384. Each mixed sum fits in (2*9/8*384 + 1)*S < 2**62.
    assert 1 <= a.shape[-1] == b.shape[0] <= 384
    h, left = split(a)
    u, v = split(b)
    return h @ u + (((h @ v) + (left @ u) + ((left @ v) >> 26)) >> 26)


def propose(f):
    # No accuracy assumption about this conversion; check the actual integers.
    return {k: np.rint(x * S).astype(np.int64) for k, x in f.items()}


def exact_gate(a, sgn, cosine):
    # Signed square roots of rational numbers in the PHYSICAL real gauge.
    V = [[1, 0, 0, 0], [0, 1 - a, a, 0], [0, -a, 1 - a, 0], [0, 0, 0, sgn]]
    A = np.zeros((16, 16), dtype=np.int64)

    def idx(i):
        return (i & 9) | ((i & 2) << 1) | ((i & 4) >> 1)

    for i in range(16):
        for j in range(16):
            x, y = idx(i), idx(j)
            r = Fr(V[x // 4][y // 4]) * V[x % 4][y % 4]
            if i % 4 in [1, 2]:
                r *= cosine * abs(cosine)
            if r:
                assert DQ[i // 4] + DQ[i % 4] == DQ[j // 4] + DQ[j % 4]
                A[i, j] = (1 if r > 0 else -1) * isqrt(
                    abs(r.numerator) * S * S // r.denominator
                )
    return A


def groups(a, right):
    d = {}
    for (left, i), x in a.items():
        d.setdefault(left + DQ[i] if right else left, []).append(((left, i), x))
    return d


def check_iso(a, left):
    # Each checked local embedding has norm <= 1+96*1025/S.
    for g in groups(a, left).values():
        m = np.concatenate([x if left else x.T for k, x in g])
        n = m.shape[1]
        assert n <= 96
        D = mul(m.T, m) - np.eye(n, dtype=np.int64) * S
        assert D.min() >= -1024 and D.max() <= 1024


def blocks(a, b):
    # Assemble all nonzero local products. Physical labels i,j together with
    # the outer left charge left determine the right charge, even after a gate.
    L = groups(a, True)
    R = groups(b, False)
    assert L.keys() == R.keys()
    out = {}
    for k, A in L.items():
        C = R[k]
        x = mul(
            np.concatenate([z for _, z in A]), np.concatenate([z for _, z in C], axis=1)
        )
        r = 0
        for (left, i), aa in A:
            c = 0
            for (_, j), bb in C:
                out[left, i * 4 + j] = x[r : r + len(aa), c : c + bb.shape[1]]
                c += bb.shape[1]
            r += len(aa)
    return out


def by_charge(U):
    out = []
    for k in range(-2, 3):
        ix = [i for i in range(16) if DQ[i // 4] + DQ[i % 4] == k]
        out.append((ix, U[np.ix_(ix, ix)]))
    return out


def apply(V, X):
    Y = {}
    for left in {key[0] for key in X}:
        for ix, G0 in V:
            vals = [X.get((left, k)) for k in ix]
            z = next((v for v in vals if v is not None), None)
            if z is None:
                continue
            stack = np.stack([v if v is not None else np.zeros_like(z) for v in vals])
            w = mul(G0, stack.reshape(len(ix), -1))
            for k, a in zip(ix, w):
                Y[left, k] = a.reshape(z.shape)
    return Y


def residual(a, b, c, d, gate):
    assert leftdims(a) == leftdims(c) and rightdims(b) == rightdims(d)
    assert rightdims(c) == leftdims(d)
    for t in (c, d):
        L, R = leftdims(t), rightdims(t)
        for (q, j), v in t.items():
            assert 0 <= j < 4 and v.shape == (L[q], R[q + DQ[j]])
    X = blocks(a, b)
    Y = blocks(c, d)
    if gate is not None:
        X = apply(gate, X)
    # For one component: <=6 input products each rounded down by <1 unit,
    # <=6 gate coefficients off by <1 unit times entries <=9/8, then two floors.
    # (6+6*9/8+2)<16. With no gate there are only two product floors.
    vectors = []
    for k in X.keys() | Y.keys():
        if k in X and k in Y:
            assert X[k].shape == Y[k].shape
        vectors.append((X.get(k, 0) - Y.get(k, 0)).ravel())
    z = np.concatenate(vectors)
    m = max(abs(int(z.min())), abs(int(z.max())))
    if m * m * len(z) < 1 << 63:
        ns = int(z @ z)
    else:
        ns = sum(int(v) ** 2 for v in z)
    return up(ns) + (16 if gate is not None else 2) * up(len(z))


def measure(X):
    # Only charge-zero bonds connect this product bra with the MPS.
    # Compute each contraction by one left/right sweep with integer floors.
    def proj(a, b):
        x = np.stack([a[0, 0], a[0, 3]])
        return mul(b[[0, 3]], x.reshape(2, -1)).reshape(x.shape[1:])

    assert sum(int(v) ** 2 for x in X[-1].values() for v in x.ravel()) < 4 * S * S
    n = len(X)
    R = [None] * (n + 1)
    R[-1] = np.array([S], dtype=np.int64)
    A = [proj(z, II) for z in X]
    for j in reversed(range(n)):
        R[j] = mul(A[j], R[j + 1])
    L = R[-1]
    w = []
    for j in range(n):
        w.append(int(mul(mul(L, proj(X[j], ZZ)), R[j + 1])))
        L = mul(L, A[j])
    return w


def verify(name, cap=56, end=80):
    a, b, h, u = CASES[name]
    assert h in [Fr(1, 2), Fr(2, 3)] and cap <= 96 and end <= 80
    co = Fr(0) if h == Fr(1, 2) else Fr(-1, 2)
    exact = [
        by_charge(exact_gate(x, sign, erase))
        for x, sign, erase in [(a, 1, co), (b, 1, 1), (u, -1, 1)]
    ]
    approx = [supergate(G(float(x), sign)) for x, sign in [(a, 1), (b, 1), (u, -1)]]
    X = [product(ZZ / S)]
    D = [{(0, j): ZZ[j : j + 1, None] for j in (0, 3)}]
    budget = 2
    records = []
    count = 0
    for t in range(1, end + 1):
        X.append(product(II / S))
        D.append({(0, j): II[j : j + 1, None] for j in (0, 3)})
        check_iso(D[-1], False)
        budget += 8
        k = min(t - 1, 2)
        for rightward in [True, False]:
            for i in range(t) if rightward else reversed(range(t)):
                gate = rightward and i % 2 == (t - 1) % 2
                if gate:
                    x, y, _ = two(X[i], X[i + 1], approx[k], cap, 1e-14)
                    if t == 1:
                        for (left, j), m in y.items():
                            if j in [1, 2]:
                                m[:] *= float(co)
                elif rightward:
                    x, y = move_right(X[i], X[i + 1])
                else:
                    x, y = move_left(X[i], X[i + 1])
                c, d = propose(x), propose(y)
                assert sum(rightdims(c).values()) <= 96
                check_iso(c if rightward else d, rightward)
                # The remaining isometries amplify by <2 in total. No use of orthogonality of losses.
                budget += 2 * residual(D[i], D[i + 1], c, d, exact[k] if gate else None)
                assert budget * 100000 < S
                count += 1
                X[i : i + 2] = [x, y]
                D[i : i + 2] = [c, d]
            if rightward:
                W = measure(D)
                err = budget + 10**7
                # For b=0 the common real source has support only on 0,1.
                # At t>=3 its rightmost possible support is t-2. Unreachable
                # occupation excesses are exactly zero, not numerical near-zeros.
                active = max(t - 1, 2) if b == 0 else t + 1
                if name == "Z9999" and t >= 24:
                    assert (
                        abs(W[0]) + err
                    ) * 650 < S  # |n0-q|<.001; binary D <= (.001)^2/s
                    assert 2 * (max(W[1:]) + err) < S - W[0] - err
                records.append(
                    dict(
                        case=name,
                        t=t,
                        scale=S,
                        budget_units=budget,
                        readout_units=10**7,
                        min_units=min(W[:active]),
                        analytic_zeros=len(W) - active,
                        w0_units=W[0],
                        peak_units=max(W[1:]),
                        replacements=count,
                    )
                )
    print(
        "Integer history OK",
        name,
        "steps",
        count,
        "max error",
        err / S,
        "min on nontrivial support",
        min((r["min_units"] - r["budget_units"] - 10**7) / S for r in records),
        flush=True,
    )
    return records


def selftest():
    rng = np.random.default_rng(661)
    for k in [1, 3, 17, 96, 384]:
        a = rng.integers(-MAX, MAX + 1, (7, k), dtype=np.int64)
        b = rng.integers(-MAX, MAX + 1, (k, 5), dtype=np.int64)
        a[0, :] = -MAX
        a[-1, :] = MAX
        b[:, 0] = MAX
        b[:, -1] = -MAX
        assert np.all(mul(a, b) == (a.astype(object) @ b.astype(object)) // S)
    for r in [Fr(13, 25), Fr(1, 3), Fr(99999, 100000)]:
        for sign in [1, -1]:
            x = G(float(r), sign).reshape(2, 2, 2, 2)
            assert (
                np.max(
                    abs(
                        exact_gate(r, sign, 1) / S
                        - np.einsum("abcd,efgh->aebfcgdh", x, x).reshape(16, 16)
                    )
                )
                < 1e-13
            )


if __name__ == "__main__":
    selftest()
    rows = verify("Z9999", 80)
    for r in rows[4:]:
        assert (abs(r["w0_units"]) + r["budget_units"] + r["readout_units"]) * 10000 < S
    write("integer_history", rows)
