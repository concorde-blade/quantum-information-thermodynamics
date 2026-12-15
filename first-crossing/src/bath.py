"""Independent non-chain stress test of the tagged-environment corollary.
V mixes each fixed-excitation space using a full complex matrix, including
one, two or three uncontrolled thermal qubits. No brickwork or path gates.
"""

from collections import defaultdict
import json
from math import pi
import numpy as np
from check import entropy, g
from model import DATA, F, category, constants, occupation, save, spectrum


def blocks(size, rng):
    en = occupation(size)
    v = np.zeros((1 << size, 1 << size), dtype=complex)
    for j in range(size + 1):
        idx = np.flatnonzero(en == j)
        a = rng.standard_normal((len(idx), len(idx))) + 1j * rng.standard_normal(
            (len(idx), len(idx))
        )
        q, r = np.linalg.qr(a)
        v[np.ix_(idx, idx)] = q * (r.diagonal() / abs(r.diagonal()))
    assert np.max(abs(v.conj().T @ v - np.eye(len(v)))) < 1e-13
    return v


def product(n, q):
    k = occupation(n)
    return q**k * (1 - q) ** (n - k)


def experiment(m, lout, a, theta, v, p, q):
    dr, db = 1 << m, 1 << lout
    dm = dr // 4
    # Direct density matrix route: prepare source pair and physically tag site 2.
    pair = np.kron([1 - p, p], [1 - q, q])
    gate = g(a, 1)
    rho = np.kron((gate * pair) @ gate.conj().T, np.diag(product(m - 2 + lout, q)))
    phase = np.repeat(
        np.tile([1, np.exp(-1j * theta), np.exp(-1j * theta), 1], 2), dm * db // 2
    )
    rho = phase[:, None] * rho * phase.conj()
    full = np.kron(np.eye(4), v)
    post = full @ rho @ full.conj().T
    em = occupation(m)
    therm = product(lout, q)

    def measure(t):
        t = t.reshape(dr, db, dr, db)
        region = t.trace(axis1=1, axis2=3)
        outer = t.trace(axis1=0, axis2=2)
        ev = np.linalg.eigvalsh(region)
        prob = region.diagonal().real
        shells = np.bincount(em, weights=prob)
        w = prob @ em - np.sort(em) @ ev[::-1]
        return ev, shells, outer, w

    e0, f0, b0, w0 = measure(rho)
    e1, f1, b1, w1 = measure(post)
    mi = entropy(e1) + entropy(np.linalg.eigvalsh(b1)) - entropy(np.kron(e0, therm))
    # Independent likelihood-operator route: compress the transported tag projection.
    cols = v[:, len(v) // 2 :]
    proj = (cols @ cols.conj().T).reshape(dm, db, dm, db)
    M = np.einsum("ibjb,b->ij", proj, therm)
    levels = occupation(m - 2)
    tags = []
    for j in range(m - 1):
        idx = np.flatnonzero(levels == j)
        vals = np.linalg.eigvalsh(M[np.ix_(idx, idx)])
        assert vals.min() >= -1e-12 and vals.max() <= 1 + 1e-12
        tags.append(np.clip(vals, 0, 1))
    L = 4 * a * (1 - a) * np.sin(theta) ** 2
    ev, mutual, low, high = spectrum(p, q, m, L, tags)
    loss = w0 - w1
    errors = dict(
        spectrum=np.max(abs(ev - e1)),
        MI=abs(mi - mutual),
        exterior=max(np.max(abs(y - np.diag(therm))) for y in [b0, b1]),
        energy_law=np.max(abs(f0 - f1)),
        loss=max(0, -loss),
    )
    if p > 0.5:
        cm, cp, *_ = constants(p, q)
        errors["bounds"] = max(
            0, low - loss, loss - high, cm * mi - loss, loss - cp * mi
        )
    elif category(p, q) == "passive":
        errors["passive"] = abs(loss)
    if p == 0.9 and q == 0.25 and lout == 1:
        cr = 79 / (6 * F(27, 11 / 3) + 3 * F(27, 13))
        errors["rank"] = max(0, loss - cr * mi)
        if m == 3:
            c3 = 34 / (3 * F(27, 13 / 3) + F(27, 13))
            errors["three"] = max(0, loss - c3 * mi)
    return mi, w0, w1, errors


def main():
    seed = 602391
    rng = np.random.default_rng(seed)
    errs = defaultdict(float)
    rows = []
    for m in (3, 4, 5):
        for lout in (1, 2, 3):
            for trial in range(5):
                v = blocks(m - 2 + lout, rng)
                a, theta = (
                    (0.5, pi / 2) if trial == 0 else (rng.random(), pi * rng.random())
                )
                for p, q in [
                    (0.05, 0.25),
                    (0.42, 0.25),
                    (0.75, 0.25),
                    (0.9, 0.25),
                    (0.97, 0.25),
                    (0.99, 0.4),
                ]:
                    mi, w0, w1, err = experiment(m, lout, a, theta, v, p, q)
                    for key, x in err.items():
                        errs[key] = max(errs[key], float(x))
                    rows.append(
                        dict(
                            m=m,
                            exterior=lout,
                            trial=trial,
                            a=a,
                            theta_pi=theta / pi,
                            p=p,
                            q=q,
                            I=mi,
                            pre_W=w0,
                            post_W=w1,
                            loss=w0 - w1,
                        )
                    )
    assert max(errs.values()) < 2e-10
    save("bath_blocks", rows)
    result = dict(seed=seed, count=len(rows), max_abs_errors=dict(errs))
    (DATA / "bath_checks.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
