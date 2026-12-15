"""Z protocol: exact moving suffix in Q(sqrt(9999), i), actual density matrix.
The physical ± measurement signs below include the two-site gauge difference.
"""

from fractions import Fraction as Fr
from math import isqrt
import numpy as np
from interval import Interval as Iv, SCALE
from base import write, save

D = 9999
root_lo = isqrt(D * SCALE**2)
sq = Iv.raw(root_lo, root_lo + 1)
q = Iv("1/4")
delta = Iv(".65")
ln3 = Iv(3).log()
F = Iv(".9") * Iv("3.6").log() + Iv(".1") * Iv("2/15").log()
threshold = F - Iv(".8") * ln3


def start(branch="Y"):
    # Real/imag, rational/radical, row, column. Denominator 40*4.
    a = np.zeros((2, 2, 8, 8), dtype=object)
    for i, w in enumerate([3, 1]):
        for r, p in enumerate([3, 14, 14, 9]):
            a[0, 0, 2 * r + i, 2 * r + i] = w * p
        b = 13 * w * (1 if branch == "Y" and i == 0 else -1)
        a[1, 0, 4 + i, 2 + i] = b
        a[1, 0, 2 + i, 4 + i] = -b
    return a, 160


def radical(x):
    return np.stack((D * x[:, 1], x[:, 0]), axis=1)


def gate(a, n, j):
    x = np.arange(2**n)
    b = 1 << (n - j - 2)
    idx = x[(x & (3 * b)) == b]
    idd = x[(x & (3 * b)) == 3 * b]
    zero = x[(x & (3 * b)) == 0]
    for t in (a, a.swapaxes(-1, -2)):
        v = t[:, :, idx, :]
        w = t[:, :, idx + b, :]
        t[:, :, idx, :] = v + radical(w)
        t[:, :, idx + b, :] = w - radical(v)
        t[:, :, idd, :] *= -100
        t[:, :, zero, :] *= 100


def density(end=80, branch="Y"):
    a, den = start(branch)
    for t in range(3, end + 1):
        n = min(t + 1, 6)
        m = 2**n
        v = np.zeros((2, 2, m, m), dtype=object)
        v[:, :, ::2, ::2] = 3 * a
        v[:, :, 1::2, 1::2] = a
        den *= 4
        for j in range((t - 1 - (t + 1 - n)) % 2, n - 1, 2):
            gate(v, n, j)
            den *= 10000
        if n > 5:
            v = v[:, :, :32, :32] + v[:, :, 32:, 32:]
        a = v
        if t >= 4:
            assert (a[0] == a[0].swapaxes(-1, -2)).all() and (
                a[1] == -a[1].swapaxes(-1, -2)
            ).all()
            assert list(a[0].trace(axis1=1, axis2=2)) == [den, 0]
            yield t, a, den


def reduce(a, keep):
    # Five sites in big-endian order. Trace out unkept sites.
    rest = [j for j in range(5) if j not in keep]
    order = list(keep) + rest
    m = 2 ** len(keep)
    h = 32 // m
    b = a.reshape(2, 2, *([2] * 10)).transpose(
        0, 1, *[2 + k for k in order], *[7 + k for k in order]
    )
    return b.reshape(2, 2, m, h, m, h).trace(axis1=3, axis2=5)


def number(x, den):
    return Iv(Fr(int(x[0]), den)) + sq * Iv(Fr(int(x[1]), den))


def probabilities(a, den):
    t = reduce(a, [0, 2, 4])
    out = [[] for _ in range(4)]
    for k in range(2):

        def diag(i):
            return number(t[0, :, 2 * i + k, 2 * i + k], den)

        mid = (diag(1) + diag(2)) / 2
        # physical |01>±i|10> maps to gauge |01>∓i|10>.
        b = number(t[1, :, 2 + k, 4 + k], den)
        for row, p in enumerate((diag(0), mid + b, mid - b, diag(3))):
            out[row].append(p)
        assert (
            (sum(r[k] for r in out) - [1 - q, q][k]).l
            <= 0
            <= (sum(r[k] for r in out) - [1 - q, q][k]).h
        )
    return out


def pair_bound(a, den, j):
    # tau_B, exact factorized diagonal; only exchange coherence possible.
    m = reduce(a, [j, 4])
    x = m[0, :, 2, 2] + m[0, :, 3, 3]
    assert np.array_equal(4 * m[0, :, 3, 3], x)
    assert np.array_equal(4 * m[0, :, 1, 1], np.array([den, 0], dtype=object) - x)
    for i in range(4):
        for k in range(4):
            if i != k and {i, k} != {1, 2}:
                assert (m[:, :, i, k] == 0).all()
    p = number(x, den)
    v = sum(number(m[i, :, 1, 2], den) * number(m[i, :, 1, 2], den) for i in (0, 1))
    return v * (Iv(1) / ((1 - p) * q) + Iv(1) / (p * (1 - q))), v


def logpos(x):
    # Reduce the argument by exact powers of two.
    assert x.l > 0
    k = 0
    while x.l < SCALE // 2:
        x = x * 2
        k -= 1
    while x.h > 2 * SCALE:
        x = x / 2
        k += 1
    return x.log() + k * ln2


ln2 = Iv(2).log()


def score(p):
    mi = Iv(0)
    d = Iv(0)
    for row, weight in zip(p, [Iv("9/16"), Iv("3/16"), Iv("3/16"), Iv("1/16")]):
        for v, b in zip(row, [1 - q, q]):
            mi += v * logpos(v / (sum(row) * b))
            d += v * logpos(v / (weight * b))
    return mi, d


def main():
    rows = []
    examples = {}
    for t, a, den in density():
        if t < 5:
            continue
        p = probabilities(a, den)
        mi, d = score(p)
        pairs, cohs = zip(*[pair_bound(a, den, j) for j in (0, 2)])
        excl = F - d + Iv.raw(0, max(y.h for y in pairs))
        power = (F - mi) / ln3
        loss = Iv(".8") - power
        # Local Y(left) and X(right), then retain their parity and the tag bit.
        par = [[p[i][j] + (p[0][j] + p[3][j]) / 2 for j in range(2)] for i in (1, 2)]
        prod = sum(
            v * logpos(v / (sum(row) * b))
            for row in par
            for v, b in zip(row, [1 - q, q])
        )
        corr = par[0][1] - q * sum(par[0])
        pk = 8 * corr * corr
        assert (
            prod.above(".16979") and corr.above(".12001") and (pk - threshold).above(0)
        )
        assert mi.above(".28822") and loss.above(".19639") and power.below(".60361")
        assert (
            excl.below(".02215")
            and d.above(".92920")
            and all(b.below("1.4e-10") for b in pairs)
        )

        if t in (5, 6, 24, 80):
            examples[t] = [[v.bounds() for v in r] for r in p]
        r = dict(
            t=t,
            even=int(t % 2 == 0),
            bits=den.bit_length(),
            MI_lo=mi.bounds()[0],
            MI_hi=mi.bounds()[1],
            D_meas_lo=d.bounds()[0],
            left_pair_hi=pairs[0].bounds()[1],
            right_pair_hi=pairs[1].bounds()[1],
            omit_one_hi=excl.bounds()[1],
            W_upper=power.bounds()[1],
            loss_lower=loss.bounds()[0],
        )
        for i, row in enumerate(p):
            for j, v in enumerate(row):
                r[f"p{i}{j}_lo"], r[f"p{i}{j}_hi"] = v.bounds()
        r.update(
            local_MI_lo=prod.bounds()[0],
            local_MI_hi=prod.bounds()[1],
            local_W_upper=((F - prod) / ln3).bounds()[1],
            cov_lo=corr.bounds()[0],
            pinsker_MI_lo=pk.bounds()[0],
        )
        r["pair_coherence_sq_lo"] = cohs[0].bounds()[0]
        if t == 80:
            assert (2 * cohs[0]).above("2.365e-11")
        rows.append(r)
        if t in (5, 6, 24, 80):
            print(
                t,
                *[
                    float(r[k])
                    for k in (
                        "MI_lo",
                        "D_meas_lo",
                        "left_pair_hi",
                        "right_pair_hi",
                        "omit_one_hi",
                        "W_upper",
                    )
                ],
                [[round(float(v.bounds()[0]), 12) for v in r] for r in p],
                flush=True,
            )
    print(
        "min MI",
        min((Fr(row["MI_lo"]), row["t"]) for row in rows),
        "max exclusion",
        max(float(row["omit_one_hi"]) for row in rows),
    )
    assert all(Fr(row["MI_lo"]) > Fr(rows[-1]["MI_hi"]) for row in rows[:-1])
    write("measurement", rows)
    save("examples", examples)


if __name__ == "__main__":
    main()
