"""Exact arithmetic checks of the passivity bounds and interval MI witnesses."""

from fractions import Fraction as R
from witness import Iv, ln3, F, threshold
from base import save, write


def slopes():
    # f(h)=min(26h,2)+min(26h,8) >= 40h(1-h)
    # g(h)=26h+min(26h,2) <= 60h(1-h)
    # Verify each quadratic exactly at endpoints and, for a convex one, at the vertex.
    for a, b in zip([R(0), R(1, 13), R(4, 13)], [R(1, 13), R(4, 13), R(1, 2)]):
        c, d = (52, 0) if b <= R(1, 13) else ((26, 2) if b <= R(4, 13) else (0, 10))
        e, f = (52, 0) if b <= R(1, 13) else (26, 2)
        for A, B, C in [(40, c - 40, d), (-60, 60 - e, -f)]:
            v = R(-B, 2 * A)
            pts = [a, b] + ([v] if a < v < b else [])
            assert all(A * x * x + B * x + C >= 0 for x in pts)
    assert 4 * R(4, 13) * (1 - R(4, 13)) == R(144, 169)
    for v in (R(1, 6), R(1, 2)):
        assert all(14 <= p <= 42 for p in [27 - 26 * v, 27, 3 + 78 * v, 27])
    assert R(23, 20) - (9 + 1 + 26 * R(1, 4) + 2 * 3) / 40 == R(47, 80)
    assert R(4, 5) - R(47, 80) == R(17, 80)


def run(t, u):
    return (1 - u) * ((t - 1) ** 2 // 4)


def main():
    slopes()
    s = Iv("3/16")
    A = Iv("2/15")
    lam = Iv("52/15")

    def g(x):
        v = A + lam * x
        return v * v.log()

    K = 4 * s * s * (g(0) + g(1) - 2 * g(Iv("1/2")))
    assert threshold.above(".07246") and threshold.below(".072461")
    assert run(80, R(4679, 4680)) == R(1, 3)
    assert run(116, R(".9999")) < R(1, 3) < run(117, R(".9999"))
    assert (1 - R(".9985") ** 2) * R(".65") / 2 < R(".001") and run(6, R(".9985")) <= R(
        1, 3
    )
    assert run(80, R(".999879")) <= R(1, 3)
    assert R(".65") * R(".000997") < R(".000649")
    assert R(8) * R(".096") ** 2 > R(".072461")
    # One-sided 95% Hoeffding for a range-one statistic and 10000 shots, ln(20)<3.
    assert (Iv(5).log() + 2 * Iv(2).log()).below(3) and R(".01225") ** 2 > R(3, 20000)
    table = []
    for code in [".3", ".8", ".93", ".99", ".9999", "1"]:
        u = Iv(code)
        d = Iv(1)
        c = Iv(1)
        for t in range(3, 121):
            d, c = u * u * d + 2 * u * (1 - u) * c, 4 * s * (1 - u) * d + u * c
            w = K * d
            lo = s * d
            hi = Iv("1.5") * lo
            active = run(t, R(code)) <= R(1, 3)
            if active:
                assert lo.below("0.212501") and hi.above("0.212499")
            if t <= 80 and code in [".93", ".99", ".9999", "1"]:
                assert w.above(".101303")
            if t <= 80 and code == ".9999":
                assert w.above(".283007")
            table.append(
                dict(
                    u=code,
                    t=t,
                    plateau=int(active),
                    cap=str(run(t, R(code))),
                    S_lo=d.bounds()[0],
                    S_hi=d.bounds()[1],
                    loss_lo=lo.bounds()[0],
                    loss_hi=min(hi.bounds()[1], ".2125", key=R),
                    I_chord_lo=w.bounds()[0],
                    W_entropy_hi=((F - w) / ln3).bounds()[1],
                )
            )
    save(
        "constants",
        dict(
            beta=ln3.bounds(),
            F=F.bounds(),
            threshold=threshold.bounds(),
            chord=K.bounds(),
            passive_initial=threshold.bounds(),
            passive_interval=[14, 42],
            exact_post="47/80",
            exact_loss="17/80",
            t116=str(run(116, R(".9999"))),
            t117=str(run(117, R(".9999"))),
        ),
    )
    write("bounds", table)
    for p in table:
        if p["t"] == 80:
            print(
                p["u"],
                *[
                    round(float(p[k]), 9)
                    for k in [
                        "S_lo",
                        "loss_lo",
                        "loss_hi",
                        "I_chord_lo",
                        "W_entropy_hi",
                    ]
                ],
            )


if __name__ == "__main__":
    main()
