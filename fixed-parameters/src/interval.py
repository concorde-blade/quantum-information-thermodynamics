"""Integer bounds (adapted from round 3). Log via atanh series with a rigorous geometric remainder."""

from fractions import Fraction
from math import isqrt


SCALE = 10**44


def ceildiv(a, b):
    return -((-a) // b)


class Interval:
    def __init__(self, x):
        if isinstance(x, Interval):
            self.l, self.h = x.l, x.h
            return
        assert not isinstance(x, float)
        x = Fraction(x) * SCALE
        self.l = x.numerator // x.denominator
        self.h = ceildiv(x.numerator, x.denominator)

    @classmethod
    def raw(cls, l, h):  # noqa: E741
        assert l <= h
        y = cls.__new__(cls)
        y.l = l
        y.h = h
        return y

    def __add__(self, x):
        y = Interval(x)
        return Interval.raw(self.l + y.l, self.h + y.h)

    __radd__ = __add__

    def __neg__(self):
        return Interval.raw(-self.h, -self.l)

    def __sub__(self, x):
        return self + (-Interval(x))

    def __rsub__(self, x):
        return Interval(x) + (-self)

    def __mul__(self, x):
        y = Interval(x)
        ends = [a * b for a in (self.l, self.h) for b in (y.l, y.h)]
        return Interval.raw(min(ends) // SCALE, ceildiv(max(ends), SCALE))

    __rmul__ = __mul__

    def __truediv__(self, x):
        y = Interval(x)
        assert y.l > 0
        ratios = [(a * SCALE, b) for a in (self.l, self.h) for b in (y.l, y.h)]
        return Interval.raw(
            min(a // b for a, b in ratios), max(ceildiv(a, b) for a, b in ratios)
        )

    def root(self):
        assert self.l >= 0
        h = isqrt(self.h * SCALE)
        return Interval.raw(isqrt(self.l * SCALE), h + int(h * h != self.h * SCALE))

    def log(self):
        x = (self - 1) / (self + 1)
        assert max(abs(x.l), abs(x.h)) * 5 <= 4 * SCALE
        z = x * x
        term = x
        total = Interval(0)
        for n in range(240):
            total += term / (2 * n + 1)
            term = term * z
        # R <= 2 (4/5)^481 / [481 (1-16/25)].
        e = ceildiv(2 * 4**481 * 25 * SCALE, 5**481 * 481 * 9)
        return 2 * total + Interval.raw(-e, e)

    def bounds(self):
        def dec(n):
            return (
                ("-" if n < 0 else "")
                + str(abs(n) // SCALE)
                + "."
                + str(abs(n) % SCALE).zfill(44)
            )

        return [dec(self.l), dec(self.h)]

    def above(self, x):
        return self.l > Interval(x).h

    def below(self, x):
        return self.h < Interval(x).l
