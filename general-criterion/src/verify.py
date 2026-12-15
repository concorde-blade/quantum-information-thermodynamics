"""Independent finite tests of the loss bound and the balanced-exchange example.

All permutations, selected excitation counts and passive energies for the example
use fractions or common integer weights. Random tests are diagnostics only.
"""

from collections import Counter
from decimal import Decimal as Dec, localcontext
from fractions import Fraction as F
from math import comb, log, sqrt
from pathlib import Path
import csv
import json
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "data"
OUT.mkdir(exist_ok=True)
A, B = F(2, 15), F(18, 5)
q = F(1, 4)
levels = [x.bit_count() for x in range(128)]
weights = [3 ** (7 - k) for k in levels]  # denominator 4^7


def group(k, s):
    return [i for i in range(128) if levels[i] == k and i >> 6 == s]


H = group(2, 1)
L = group(1, 0)[0]
Lij = group(3, 0)[:9]
assert len(set(H + [L] + Lij)) == 16
flag0 = [int(x >= 64) for x in range(128)]
flag1 = flag0.copy()
for x in H + [L] + Lij:
    flag1[x] ^= 1


def save(name, xs):
    with (OUT / f"{name}.csv").open("w", newline="") as f:
        c = csv.DictWriter(f, fieldnames=xs[0].keys(), lineterminator="\n")
        c.writeheader()
        c.writerows(xs)


def at(f):
    return [
        F(w, 4**7) * (A + (B - A) * ((1 - f) * u + f * v))
        for u, v, w in zip(flag0, flag1, weights)
    ]


def work(p, extra=False):
    e = levels
    if extra:
        e = [k + i for k in e for i in (0, 1)]
        p = [w * x for w in p for x in (1 - q, q)]
    E = sum(k * x for k, x in zip(e, p))
    assert sum(p) == 1 and E == F(12, 5) + extra * q
    return E - sum(k * x for k, x in zip(sorted(e), sorted(p, reverse=True)))


def information(f):
    # Equal weighted changed sets. High-precision logs are for display only.
    def term(x):
        y = Dec(x.numerator) / Dec(x.denominator)
        return y * y.ln()

    with localcontext() as ctx:
        ctx.prec = 48
        return (
            Dec(6 * 243)
            / 4**7
            * (term(A) + term(B) - term(A + (B - A) * f) - term(B - (B - A) * f))
        )


def fmax(n):
    # Exact thermal probability of all selected parents; 3 children per parent.
    c = [comb(n, k) for k in range(n + 1)] + [0]
    ww = [3 ** (n - k) for k in range(n + 1)]
    num = sum(min(x, y // 3) * w for x, y, w in zip(c, c[1:], ww))
    peak = max(x * w for x, w in zip(c, ww))
    assert 0 <= 4**n - peak - num <= 3**n  # integer-floor error
    return F(num, 4**n)


def edge_swaps(n):
    # Number states in computational order, independent of shell-sum formula.
    shells = [[x for x in range(2**n) if x.bit_count() == k] for k in range(n + 1)]
    for parents, children in zip(shells, shells[1:]):
        for u, mu in enumerate(parents[: len(children) // 3]):
            for i in range(3):
                nu = children[3 * u + i]
                yield (H[i], mu), (L, nu)
                for j in range(3):
                    yield (H[3 + j], nu), (Lij[3 * i + j], mu)


def explicit(n):
    # Common denominator 15*4^(7+n). Each computational pair is checked.
    swaps = list(edge_swaps(n))
    used = set()
    dr = [0] * 128
    db = [0] * 2**n
    for (i, mu), (j, nu) in swaps:
        assert (i, mu) not in used and (j, nu) not in used
        used.update([(i, mu), (j, nu)])
        assert i != j and mu != nu and flag0[i] and not flag0[j]
        assert levels[i] + mu.bit_count() == levels[j] + nu.bit_count()
        v = 52 * weights[i] * 3 ** (n - mu.bit_count())
        dr[i] -= v
        dr[j] += v
        db[mu] -= v
        db[nu] += v
    assert not any(db) and sum(k * x for k, x in zip(levels, dr)) == 0
    f = fmax(n)
    for x in [F(1), F(7, 9), F(8, 9)]:
        assert [p + x * F(v, 15 * 4 ** (7 + n)) for p, v in zip(at(0), dr)] == at(f * x)
    return len(swaps)


def complex_test():
    # Independent 2^10 density-matrix calculation, including quantum coherences.
    # Nonzero off-diagonal elements must vanish in BOTH partial traces.
    n = 3
    b = 2**n
    rb = 128 * b
    tau = np.array([3 ** (n - k.bit_count()) / 4**n for k in range(b)])
    pin = np.kron(np.array(at(0), float), tau)
    S0 = -pin @ np.log(pin)
    rows = []
    for v in [F(7, 9), F(8, 9), F(1)]:
        c, s = sqrt(1 - v), sqrt(v)
        U = np.eye(rb, dtype=complex)
        for (i, mu), (j, nu) in edge_swaps(n):
            r, t = i * b + mu, j * b + nu
            U[r, r] = U[t, t] = c
            U[r, t] = U[t, r] = -1j * s
        M = (U * pin) @ U.conj().T
        Z = M.reshape(128, b, 128, b)
        rho = Z.trace(axis1=1, axis2=3)
        bath = Z.trace(axis1=0, axis2=2)
        p = np.linalg.eigvalsh(rho)
        W = np.real(np.diag(rho) @ levels) - np.sort(levels) @ p[::-1]
        mi = -p @ np.log(p) - tau @ np.log(tau) - S0
        f = fmax(n) * v
        error = max(
            np.max(np.abs(rho - np.diag(np.array(at(f), float)))),
            np.max(np.abs(bath - np.diag(tau))),
            abs(W - float(work(at(f)))),
            abs(mi - float(information(f))),
        )
        assert error < 1e-12
        rows.append(
            dict(
                f=str(f),
                v=str(v),
                work=float(W),
                mutual_info=float(mi),
                max_err=float(error),
            )
        )
    return rows


def ratio_const(p, q):
    a, b = (1 - p) / (1 - q), p / q
    r = (1 - q) / q
    g = sqrt(p * (1 - p)) / (1 - q)

    def h(y, z):
        return y * log(y / z) + z - y

    return min(
        (2 * b - (1 + r) * g) / h(b, a),
        ((1 + r) * g - 2 * a) / h(a, b),
        (g - a) / h(a, 1),
        (b - r * g) / h(b, 1),
    )


def log_bounds(x):
    # Exact rational enclosure via log(x)=2 atanh((x-1)/(x+1)). x >= 1.
    t = (x - 1) / (x + 1)
    assert F(0) <= t < F(1)
    m = 120
    y = 2 * sum(t ** (2 * i + 1) / (2 * i + 1) for i in range(m))
    e = 2 * t ** (2 * m + 1) / ((2 * m + 1) * (1 - t * t))
    return y, y + e


def constants():
    # Verify the active minimum and decimal limits without floating comparisons.
    l3, u3 = log_bounds(F(3))
    l27, u27 = 3 * l3, 3 * u3
    la, ua = log_bounds(1 / A)
    lb, ub = log_bounds(B)
    a, b = A, B
    g = F(2, 5)
    r = 3
    den = [
        (b * l27 - b + a, b * u27 - b + a),
        (b - a - a * u27, b - a - a * l27),
        (1 - a - a * ua, 1 - a - a * la),
        (b * lb - b + 1, b * ub - b + 1),
    ]
    num = [2 * b - (1 + r) * g, (1 + r) * g - 2 * a, g - a, b - r * g]
    assert all(0 < u <= v for u, v in den)
    hull = [(p / v, p / u) for p, (u, v) in zip(num, den)]
    assert hull[1] == (F(10) / (26 - l27), F(10) / (26 - u27))
    assert all(hull[1][1] < hull[j][0] for j in [0, 2, 3])
    assert F(".44044785711") < hull[1][0] <= hull[1][1] < F(".44044785712")
    assert (
        F("2.29032885700")
        < F(52) / (26 - l27)
        < F(52) / (26 - u27)
        < F("2.29032885702")
    )
    return [[float(x) for x in t] for t in hull]


def random_tests():
    # No chain, no matching of energy distributions, no postselection.
    rng = np.random.default_rng(24680246)
    rows = []
    max_err = 0

    def entropy(x):
        return -x @ np.log(x)

    def info(r, tau):
        return -entropy(np.linalg.eigvalsh(r)) - r.diagonal().real @ np.log(tau)

    def ergotropy(r, e):
        return r.diagonal().real @ e - np.linalg.eigvalsh(r)[::-1] @ np.sort(e)

    def gibbs(e, beta):
        a = np.exp(-beta * e)
        return a / a.sum()

    ha = [[0], [0, 1], [0, 1, 1, 2], [0, 0, 2, 3, 4], [0, 1, 1, 1, 2, 2, 2, 3]]
    # Integers or half-integers; the last external spectrum is not on the source lattice.
    hb = [[0, 1], [0, 1, 1, 2], [0, 0.5, 1, 1.5, 2.5]]
    for q0 in [0.15, 0.25, 0.35, 0.45]:
        r = (1 - q0) / q0
        beta = log(r)
        upper = r**2 / (1 + r**2)
        for p0 in [0.5 + 0.18 * (upper - 0.5), 1 - q0, upper]:
            c = ratio_const(p0, q0)
            for a_id, ea0 in enumerate(ha):
                for b_id, eb0 in enumerate(hb):
                    ea = np.array(ea0)
                    eb = np.array(eb0)
                    er = np.concatenate([ea, ea + 1])
                    e = (er[:, None] + eb).ravel()
                    tr = gibbs(er, beta)
                    tb = gibbs(eb, beta)
                    pr = np.kron([1 - p0, p0], gibbs(ea, beta))
                    p = np.kron(pr, tb)
                    wr = ergotropy(np.diag(pr), er)
                    fr = info(np.diag(pr), tr)
                    assert abs(wr - (2 * p0 - 1)) < 1e-12
                    for trial in range(4):
                        U = np.zeros((len(e), len(e)), complex)
                        for z in np.unique(e):
                            ix = np.flatnonzero(e == z)
                            shape = (len(ix), len(ix))
                            M = rng.normal(size=shape) + 1j * rng.normal(size=shape)
                            U[np.ix_(ix, ix)] = np.linalg.qr(M)[0]
                        assert not np.any(U[e[:, None] != e])
                        rb = ((U * p) @ U.conj().T).reshape(
                            len(er), len(eb), len(er), len(eb)
                        )
                        R = rb.trace(axis1=1, axis2=3)
                        T = rb.trace(axis1=0, axis2=2)
                        mi = (
                            entropy(np.linalg.eigvalsh(R))
                            + entropy(np.linalg.eigvalsh(T))
                            - entropy(p)
                        )
                        DB = info(T, tb)
                        X = fr - info(R, tr)
                        loss = wr - ergotropy(R, er)
                        a, b = (1 - p0) / (1 - q0), p0 / q0
                        h = a * log(a / b) - a + b
                        delta = 0.0
                        V = 0.0
                        missing = 0.0
                        for k in np.unique(er):
                            ix = np.flatnonzero(er == k)
                            wt = tr[ix[0]]
                            x = (np.linalg.eigvalsh(R[np.ix_(ix, ix)]) / wt - a) / (
                                b - a
                            )
                            assert x[0] > -1e-10 and x[-1] < 1 + 1e-10
                            m = int(np.sum(ix >= len(ea)))
                            V += wt * (x @ (1 - x))
                            missing += wt * (m - sum(x[len(x) - m :]))
                            delta += abs(R.diagonal().real[ix].sum() - pr[ix].sum()) / 2
                        upperbound = 2 * (b - a) / h * X + 2 * delta
                        assert X >= h * V - 1e-11
                        assert loss <= 2 * (b - a) * missing + 1e-11
                        assert (b - a) * missing <= (b - a) * V + delta + 1e-11
                        assert loss <= upperbound + 1e-11
                        err = max(
                            abs(X - mi - DB),
                            abs(
                                X
                                - beta * (pr - R.diagonal().real) @ er
                                - entropy(np.linalg.eigvalsh(R))
                                + entropy(pr)
                            ),
                        )
                        assert err < 1e-11 and loss - c * X >= -1e-11 and X >= -1e-11
                        max_err = max(max_err, err)
                        rows.append(
                            dict(
                                q=q0,
                                p=p0,
                                ancilla=a_id,
                                bath=b_id,
                                trial=trial,
                                c=c,
                                MI=mi,
                                D_B=DB,
                                deficit=X,
                                loss=loss,
                                slack=loss - c * X,
                                shell_tv=delta,
                                upper_slack=upperbound - loss,
                            )
                        )
    save("random_checks", rows)
    return dict(
        count=len(rows),
        max_balance_error=max_err,
        min_slack=min(r["slack"] for r in rows),
        min_upper_slack=min(r["upper_slack"] for r in rows),
    )


def limits():
    # A direct passive-energy calculation for small m, in units of a*omega_m.
    def ergotropy(pop, en):
        return sum(k * x for k, x in zip(en, pop)) - sum(
            k * x for k, x in zip(sorted(en), sorted(pop, reverse=True))
        )

    for m in range(2, 13):
        pop = []
        mixed = []
        en = []
        for k in range(m + 2):
            weight = F(3) ** (m - k)
            lo = comb(m, k) if k <= m else 0
            hi = comb(m, k - 1) if k else 0
            shell = [weight] * lo + [weight * 27] * hi
            pop += shell
            en += [k] * len(shell)
            mixed += shell if k != m else [F(27 * m + 1, m + 1)] * (m + 1)
        assert ergotropy(pop, en) - ergotropy(mixed, en) == 10
    # Three thermal labels give exactly zero mean phase.
    assert 2 * F(27, 64) * F(5, 27) - F(10, 64) == 0
    factors = []
    for h in range(2, 13):
        m = 2**h - 1
        r = (m * B + A) / (m + 1)
        x = m * float(B) * log(B / r) + float(A) * log(A / r)
        factors.append(dict(m=m, ratio=float(10 * A) / x))
        assert factors[-1]["ratio"] > 10 / (26 - log(27))
    # Energy-preserving swap at p=27/28 beyond the stated family.
    ea = [0, 1, 3]
    er = ea + [1 + k for k in ea]
    pr = [x * y for x in [F(1, 28), F(27, 28)] for y in [F(27, 37), F(9, 37), F(1, 37)]]
    x = (pr[3] - 9 * pr[2]) / 10
    post = pr.copy()
    post[3] -= x
    post[2] += x
    assert er[3] + 2 == er[2] and x == F(18, 259)
    assert (ergotropy(pr, er), ergotropy(post, er)) == (F(245, 259), F(248, 259))
    # The same-ergotropy dephasing counterexample. The two inner eigenvalues change.
    for middle in [(F(3, 20), F(7, 20)), (F(1, 5), F(3, 10))]:
        assert ergotropy([F(1, 20), *middle, F(9, 20)], [0, 1, 1, 2]) == F(4, 5)
    return dict(sharpness=factors, p_outside=["245/259", "248/259"])


def main():
    c = ratio_const(0.9, 0.25)
    assert abs(c - 10 / (26 - log(27))) < 1e-14
    fg = Counter(levels[i] for i in range(128) if flag1[i])
    assert [fg[k] for k in range(8)] == [0, 2, 0, 24, 20, 15, 6, 1]
    assert work(at(0)) == work(at(0), True) == F(4, 5)
    assert F(4, 5) - work(at(1)) == F(2187, 20480)
    assert F(4, 5) - work(at(1), True) == F(6561, 81920)
    assert fmax(3) == F(9, 16)
    assert work(at(F(7, 16)), True) == F(53629, 81920) and work(
        at(F(9, 16)), True
    ) == F(83911, 131072)
    assert work(at(F(7, 16))) == F(213787, 327680) and work(at(F(9, 16))) == F(
        204661, 327680
    )
    graph = [dict(n=n, swaps=explicit(n), f_max=str(fmax(n))) for n in range(1, 13)]
    curve = []
    for f in sorted({F(k, 400) for k in range(401)} | {F(7, 16), F(9, 16)}):
        p = at(f)
        x = information(f)
        w = work(p)
        wp = work(p, True)
        assert abs(x - information(1 - f)) < Dec("1e-42")
        assert F(4, 5) - w >= f * F(2187, 20480)
        assert float(F(4, 5) - w) + 1e-13 >= c * float(x)
        curve.append(
            dict(
                f=str(f),
                MI=str(x),
                work=str(w),
                loss=str(F(4, 5) - w),
                work_with_spectator=str(wp),
            )
        )
    save("mi_work", curve)
    seq = []
    for n in [
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        12,
        16,
        24,
        32,
        48,
        64,
        80,
        96,
        128,
        192,
        256,
        384,
        512,
        768,
        1024,
        1536,
        2048,
    ]:
        f = fmax(n)
        seq.append(
            dict(
                n=n,
                f=float(f),
                MI=float(information(f)),
                loss=float(F(4, 5) - work(at(f))),
                loss_spectator=float(F(4, 5) - work(at(f), True)),
            )
        )
    save("bath_sizes", seq)
    audit = dict(
        constant_ratios_display=constants(),
        extra=limits(),
        c=c,
        rank_changes=[fg[k] for k in range(8)],
        passive_target=str(F(12, 5) - work(at(1))),
        target_loss=str(F(4, 5) - work(at(1))),
        target_loss_with_spectator=str(F(4, 5) - work(at(1), True)),
        matching=graph,
        ten_qubits=complex_test(),
        random=random_tests(),
    )
    (OUT / "checks.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    print(seq[-1])


if __name__ == "__main__":
    main()
