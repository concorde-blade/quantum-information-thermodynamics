"""Certify the stronger special-point upper bounds using integer powers only.
A linear combination of logarithms is represented by a list of rational pairs
(coefficient, argument). Clear denominators and compare two positive integers.
"""

from fractions import Fraction as Q
from math import log, lcm, pi
import json
from model import DATA, save
from check import direct, circuit


def scale(x, L):
    return [(Q(x) * a, b) for a, b in L]


def F(x):
    return [(Q(27), Q(27)), (x - 27, 27 - x), (-1 - x, 1 + x)]


def U(x):
    return x + min(2, x)


def val(L):
    return sum(float(a) * log(b) for a, b in L)


def sign(L):
    den = lcm(*(Q(a).denominator for a, b in L))
    lft = rgt = 1
    for a, b in L:
        a = Q(a) * den
        b = Q(b)
        assert a.denominator == 1 and b > 0
        if int(a) < 0:
            b = 1 / b
        lft *= b.numerator ** abs(int(a))
        rgt *= b.denominator ** abs(int(a))
    return (lft > rgt) - (lft < rgt)


def certify(label, C, x, terms, exact, rows):
    num, den = C
    # C*(sum F) subtraction after multiplying everything by its positive denominator.
    L = []
    for coeff, t in terms:
        L += scale(coeff * U(t), den) + scale(-coeff * num, F(t))
    result = sign(L)
    assert result == (-1 if not exact else 0), (label, x, result)
    rows.append(
        dict(
            case=label,
            root=str(x),
            sign_exact=result,
            value_display=0.0 if exact else val(L) / val(den),
        )
    )


def main():
    # Open set of sharp lower constants, including the limiting test point on the boundary.
    assert 27**108 < 23**108 * 5**11 and 27**135 < 14**140 * 5**47
    assert Q(125, 16) > (1 + Q(7, 4)) ** 2 and 75 > (1 + Q(153, 20)) ** 2
    assert (Q(23, 5)) ** 2 < 25
    # The chains of memory eigenvectors. C is numerator/denominator with a log-linear denominator.
    z = Q(13)
    t = Q(13, 2)
    one = Q(1)
    base = Q(11, 3)
    C = (79, scale(6, F(base)) + scale(3, F(z)))
    T = (34, scale(3, F(Q(13, 3))) + F(z))
    rows = []
    assert sign([(Q(79), Q(41, 15))] + scale(-1, C[1])) < 0
    assert sign(scale(15, C[1]) + scale(-79, F(z))) > 0
    for x in [Q(0), Q(5, 9), Q(2), base, t]:
        y = min(z, 3 * max(3, 1 + x) - 1)
        v = min(z, 8 + 9 * x)
        terms = [(one, x), (Q(1, 3), y), (Q(1, 9), v), (Q(1, 18), z)]
        certify("rank0", C, x, terms[:1], x == 0, rows)
        certify("rank1", C, x, terms[:2], False, rows)
        certify("rank2plus", C, x, terms, x == base, rows)
    for x in [Q(0), Q(2, 3), Q(2), Q(13, 3), t]:
        y = min(3 * x, 26 - 3 * x)
        certify("m3_root", T, x, [(one, x)], x == 0, rows)
        certify("m3_both", T, x, [(Q(3), x), (one, y)], x in (Q(0), Q(13, 3)), rows)
    # Relative spectral units 1/160; sorted energy groups for the saturating three-site example.
    groups = [[Q(68)], [Q(27), Q(16), Q(14)], [Q(9), Q(9), Q(14)], [Q(3)]]
    assert all(min(g) >= max(h) for g, h in zip(groups, groups[1:]))
    assert sum(sum(g) for g in groups) == 160
    assert Q(14, 10) - sum(j * sum(g) for j, g in enumerate(groups)) / 160 == Q(47, 80)
    low = T[0] / val(T[1])
    upper = C[0] / val(C[1])
    assert low < upper
    pre, post = direct(3, 0.9, 0.25, circuit(3, 0.5, pi / 2, 2 / 3, "Y"))
    observed = (pre[0] - post[0]) / post[1]
    assert abs(observed - low) < 1e-12
    # This comparison, like the endpoint signs, is exact.
    assert sign(scale(34, C[1]) + scale(-79, T[1])) < 0
    assert sign(scale(79, F(13)) + scale(-15, C[1])) < 0
    save("endpoint_signs", rows)
    info = dict(
        c_rank=upper,
        c_three=low,
        three_site_direct=float(observed),
        integer_signs=len(rows),
    )
    (DATA / "rank_certificate.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    main()
