#!/usr/bin/env python3
"""Certify the checked-in TreePM polynomials with Arb real balls.

Run python3 tools/verify_short_force_tables.py with mpmath and python-flint
(tested with 1.3.0 and 0.8.0). Neither is needed to build or run HYOWON.
The generator proposes binary64 coefficients and bounds. This check only
uses the emitted dyadics and the analytic error formulae, never its
60-digit function evaluations as enclosures. It covers the two tables,
not the other operations in the pair force or an entire tree walk.
"""

import io
from pathlib import Path

from flint import arb, arb_poly, ctx

import generate_short_force_tables as gen


TABLE = Path(__file__).resolve().parents[1] / "include/hyowon/gravity/short_force_tables.inc"


def certify(j, coefficients, bound):
    # Fix the intended table geometry independently of the generator.
    n = 11
    a, b = arb(j) / 16, arb(j + 1) / 16
    h = arb(1) if j == 0 else arb(1) / 2
    sqrt_pi = arb.pi().sqrt()
    small = j < 32

    def value(q):
        m = (q / 2).erfc() + q * (-q * q / 4).exp() / sqrt_pi
        return (1 - m) / q**3 if small else m

    # Interpolate in the actual local variable. All nodes have q > 0.
    # Enclose the ideal monomial coefficients using divided differences,
    # independently of the generator's discrete cosine transform.
    x = [(arb(2 * k + 1) / (2 * n)).cos_pi() for k in range(n)]
    s = [(t + 1) / 2 if j == 0 else t / 2 for t in x]
    y = [value((2 * j + 1 + t) / 32) for t in x]
    poly = arb_poly.interpolate(s, y, algorithm="newton")
    c = [arb(t) for t in coefficients]
    discrepancy = sum(abs(poly[k] - c[k]) * h**k for k in range(n))

    # B bounds Horner's absolute error, Y bounds the exact partial value
    # for the stored coefficients. Allow u|exact| on multiplication,
    # u|rounded| on addition, and half a subnormal per rounding.
    u = arb(2) ** -53
    error, size = arb(0), abs(c[-1])
    for ck in reversed(c[:-1]):
        previous = size
        size = abs(ck) + h * previous
        error = (h * ((1 + u) * error + u * previous) + u * size + arb(2) ** -1074) / (1 - u)

    # Both functions are positive and decreasing. M' = -q^2 exp(-q^2/4)/(2 sqrt(pi)).
    # g(q) = integral_0^1 t^2 exp(-q^2 t^2/4) dt / (2 sqrt(pi)).
    minimum = value(b)

    # Cauchy's derivative estimate times the monic Chebyshev node product.
    # A single valid circle radius suffices. For M stay in Re(z) >= 0.
    # On the circle about xi in [a,b], Re(z^2) >= min_{-1<=t<=1}
    # xi^2 + 2 xi R t + R^2 (2 t^2 - 1), minimized at xi=a.
    margin = minimum * arb(bound) - discrepancy - error
    for k in range(1, 401):
        radius = (8 if small else a) * arb(k) / 400
        if small:
            maximum = ((b + radius) ** 2 / 4).exp() / (6 * sqrt_pi)
        else:
            lowest = (a - radius) ** 2 if k <= 200 else a * a / 2 - radius**2
            maximum = (-lowest / 4).exp() * (1 + (b + radius) / sqrt_pi)
        if 2 * maximum * ((b - a) / (4 * radius)) ** n < margin:
            return
    raise ValueError(f"interval {j}: could not certify polynomial error")


def main():
    rows = gen.build()
    generated = io.StringIO()
    gen.emit(rows, generated)
    if TABLE.read_bytes() != generated.getvalue().encode("ascii"):
        raise ValueError("the generated file differs from the checked-in table")
    if (gen.PER_UNIT, gen.Q_SPLIT, gen.Q_MAX, gen.DEGREE) != (16, 2, 12, 10):
        raise ValueError("unexpected short-force table geometry")
    with ctx.workprec(256):
        for j, coefficients, relative in rows:
            certify(j, coefficients, gen.round_up(relative))
    print(f"Certified all {len(rows)} intervals, including Horner rounding.")


if __name__ == "__main__":
    main()
