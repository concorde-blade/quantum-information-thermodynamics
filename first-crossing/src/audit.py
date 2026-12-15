"""Exact stress test of the passive-sorting argument plus high-precision limits.
Paired rows here are arbitrary contractions, NOT additional physical circuits.
"""

from fractions import Fraction as Q
from decimal import Decimal as D, getcontext
from math import comb, log
from random import Random
import json
from model import DATA, save, flat_gap, constants


def regression():
    # The x=4 tangent on [2,8] and the horizontal tangent at 13 on [8,13].
    assert 23**2 < 27 * 5**2
    assert 23**25 * 5**3 > 27**25
    assert 14**28 > 27**22
    # 4 F(13) < 15 F(2).
    assert 27**297 * 14**112 > 25**375 * 3**45

    def ln(x):
        # Rational enclosure: ln x = 2 atanh((x-1)/(x+1)); scale by powers of two.
        def small(y):
            t = (y - 1) / (y + 1)
            N = 80
            assert 0 <= t <= Q(1, 3)
            low = 2 * sum(t ** (2 * i + 1) / (2 * i + 1) for i in range(N))
            return low, low + 2 * t ** (2 * N + 1) / ((2 * N + 1) * (1 - t * t))

        m = x.bit_length() - 1
        return tuple(a * m + b for a, b in zip(small(Q(2)), small(Q(x, 2**m))))

    lo27, u = ln(27)
    ll, uu = ln(14)
    assert Q(".60682615108455") < 2 / u < 2 / lo27 < Q(".60682615108456")
    assert (
        Q(".99377300820143")
        < 15 / (27 * u - 28 * ll)
        < 15 / (27 * lo27 - 28 * uu)
        < Q(".99377300820144")
    )
    return dict(lower=2 / log(27), upper=15 / (27 * log(27) - 28 * log(14)))


def activation():
    # Passive energy of a product source and m-1 thermal qubits; exact rational sorting.
    p, q = Q(97, 100), Q(1, 4)

    def work(m):
        prob = []
        for i in range(1 << m):
            src = i >> (m - 1)
            j = i.bit_count() - src
            prob.append((p if src else 1 - p) * q**j * (1 - q) ** (m - 1 - j))
        en = sorted(i.bit_count() for i in range(1 << m))
        assert sum(prob) == 1
        return (
            p + (m - 1) * q - sum(e * y for e, y in zip(en, sorted(prob, reverse=True)))
        )

    a, b = work(4), work(5)
    assert (a, b, b - a) == (Q(787, 800), Q(6401, 6400), Q(21, 1280))
    return dict(W_R=str(a), W_RB=str(b), gap=str(b - a))


def exact_pairs():
    rng = Random(294163)
    rows = []
    for m in range(3, 11):
        energies = [k for k in range(m + 1) for _ in range(comb(m, k))]
        for r in [Q(3, 2), Q(2), Q(3), Q(7)]:
            # Include every band transition, one value just across r^3 and long jumps.
            for z in [
                (r + 1) / 2,
                (r + r**2) / 2,
                r**2,
                (r**2 + r**3) / 2,
                r**3,
                Q(1001, 1000) * r**3,
                r**4,
                r**8,
            ]:
                R, S = r.numerator, r.denominator
                Z, V = z.numerator, z.denominator
                w = [R ** (m - k) * S**k for k in range(m + 1)]
                A, B = 64 * V, 64 * Z
                low = max(Q(1), z / r**2)
                high = min(r, z / r)
                if r < z <= r**3:
                    low = high = (
                        low + high
                    ) / 2  # an alternative admissible rational cut
                elif z > r**3:
                    low, high = r, z / r**2
                radi = 0
                while r ** (radi + 1) < z:
                    radi += 1
                for h in [0, 1, 2, 3]:
                    initial = []
                    final = []
                    pairs = []
                    for k in range(m + 1):
                        nh = comb(m - 1, k - 1) if k else 0
                        nl = comb(m - 1, k) if k < m else 0
                        cnt = comb(m - 2, k - 1) if 1 <= k < m else 0
                        initial.extend([w[k] * B] * nh + [w[k] * A] * nl)
                        final.extend([w[k] * B] * (nh - cnt) + [w[k] * A] * (nl - cnt))
                        for j in range(cnt):
                            shift = (Z - V) * (
                                [1, 32, (j % 2) * 32][h] if h < 3 else rng.randrange(33)
                            )
                            pairs.append((k, shift))
                            final.extend([w[k] * (B - shift), w[k] * (A + shift)])
                    initial.sort(reverse=True)
                    final.sort(reverse=True)
                    assert len(initial) == len(final) == 2**m and sum(initial) == sum(
                        final
                    )
                    loss = sum(k * (y - x) for k, x, y in zip(energies, initial, final))
                    assert loss >= 0
                    if z <= r:
                        assert loss == 0
                        lower = upper = 0
                    else:
                        offset = 0
                        for j in range(m):
                            offset += comb(m, j)
                            assert max(initial[offset], low * A * w[j]) <= min(
                                initial[offset - 1], high * A * w[j]
                            )
                        a = min(low - 1, z - high) * A
                        b = min(r * low - 1, z - r * high) * A
                        lower = sum(w[k] * (min(d, a) + min(d, b)) for k, d in pairs)
                        upper = sum(2 * radi * w[k] * d for k, d in pairs)
                        assert lower <= loss <= upper
                        if z <= r**3:
                            cond = sum(
                                w[k]
                                * (
                                    min(d, A * (z - max(r, z / r)))
                                    + min(d, A * (min(r, z / r) - 1))
                                )
                                for k, d in pairs
                            )
                            assert loss <= cond
                    rows.append(
                        dict(
                            m=m,
                            r=str(r),
                            z=str(z),
                            pattern=h,
                            norm=sum(initial),
                            loss_int=loss,
                            lower_int_units=str(lower),
                            upper_int_units=str(upper),
                        )
                    )
    save("paired_stress", rows)
    return len(rows)


def cold_curve():
    # L=1 and m=4. Directly sort all 16 probabilities, without using the cold formula.
    q = D(1) / 4
    p = D(1) / 20
    s = q * (1 - q)
    A = p / q
    B = (1 - p) / (1 - q)
    r = (1 - q) / q
    n = [k.bit_count() for k in range(16)]
    w = [q**k * (1 - q) ** (4 - k) for k in range(5)]
    pre = [w[k] * (A if i >= 8 else B) for i, k in enumerate(n)]

    def passive(y):
        return sum(k * v for k, v in zip(sorted(n), sorted(y, reverse=True)))

    def entropy(y):
        return -sum(v * v.ln() for v in y)

    target = 1 / (8 * s * (B / A).ln())
    rows = []
    for index in range(1, 81):
        u = D(10) ** (-D(index) / 4)
        b = 1 - 2 * q
        disc = (1 - u) * ((1 - u) ** 2 + 4 * u * b * b).sqrt()
        center = [(1 - b * u * u + i * disc) / 2 for i in [-1, 1]]
        eta = [q * u * u, *center, 1 - (1 - q) * u * u]
        post = []
        for j, h in zip([1, 2, 2, 3], eta):
            delta = (B - A) * min(h, 1 - h)
            post.extend(
                [w[j] * r * B, w[j] * (B - delta), w[j] * (A + delta), w[j] * A / r]
            )
        loss = passive(post) - passive(pre)
        mi = entropy(post) - entropy(pre)
        exact = w[1] * min((B - A) * q * u * u, B / r - A) + w[3] * min(
            (B - A) * min(eta[3], 1 - eta[3]), B - r * A
        )
        assert abs(exact - loss) < D("1e-81") and mi > 0
        rows.append(
            dict(
                u=u,
                loss=loss,
                I=mi,
                ratio=loss / mi,
                scaled=loss / (u * mi),
                target=target,
            )
        )
    assert abs(rows[-1]["scaled"] - target) < D("1e-18")
    save("cold_limit", rows)
    return float(target)


def phase_curve():
    # Perfect propagation. Approach the sharp lower coefficient with small phase contrast.
    q = D(1) / 4
    s = q * (1 - q)
    rows = []
    grid = (
        {D(10) ** (-D(k) / 10) for k in range(201)}
        | {D(k) / 200 for k in range(20, 201)}
        | {D(64) / 169}
    )
    for L in sorted(grid, reverse=True):
        x = 13 * (1 - (1 - 4 * s * L).sqrt())
        # Conditional order is globally checked by sorting the 16-entry list (m=4).
        post = [
            pw * v / 40
            for pw in [(1 - q) ** 2, s, s, q * q]
            for v in [D(3), 27 - x, 1 + x, D(9)]
        ]
        e = sorted(i.bit_count() for i in range(16))
        loss = sum(energy * v for energy, v in zip(e, sorted(post, reverse=True))) - D(
            ".85"
        )
        mi = (27 * D(27).ln() - (27 - x) * (27 - x).ln() - (1 + x) * (1 + x).ln()) / 40
        assert loss > 0 and mi > 0
        if x <= 2:
            assert abs(loss - x / 20) < D("1e-81")
        rows.append(dict(L=L, x=x, loss=loss, I=mi, ratio=loss / mi))
    assert abs(rows[-1]["ratio"] - 2 / D(27).ln()) < D("1e-18")
    save("phase_limit", rows)


def main():
    getcontext().prec = 96
    result = regression()
    result["activation"] = activation()
    result["pairs"] = exact_pairs()
    result["scaled_cold"] = cold_curve()
    phase_curve()
    save(
        "infinite_temperature",
        [
            dict(m=m, loss=flat_gap(m, 0.9), scaled=flat_gap(m, 0.9) / m**0.5)
            for m in [4, 8, 16, 32, 64, 128, 256, 512, 1024]
        ],
    )
    points = []
    for q in [0.125, 0.25, 0.4]:
        for p in [0.51, 0.62, 0.75, 0.9, 0.97, 0.999]:
            lo, hi, a, b, sharp = constants(p, q)
            points.append(
                dict(
                    q=q,
                    p=p,
                    c_minus=lo,
                    c_plus=hi,
                    cut_margin_1=a,
                    cut_margin_2=b,
                    sharp_test=sharp,
                )
            )
    save("constants", points)
    (DATA / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
