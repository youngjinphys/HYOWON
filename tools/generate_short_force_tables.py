#!/usr/bin/env python3
"""Generate include/hyowon/gravity/short_force_tables.inc.

The binary64 TreePM pair force needs two functions of q = r / r_s:

    g(q)   = (1 - M(q)) / q^3          for 0 <= q < Q_SPLIT,
    M(q)   = erfc(q / 2) + q / sqrt(pi) exp(-q^2 / 4)   for Q_SPLIT <= q < Q_MAX,

where M is the Gaussian short-range multiplier of the force. g is the entire
function (1 / sqrt(pi)) sum_k (-q^2 / 4)^k / (2 k! (2k + 3)).

Each interval [j / 16, (j + 1) / 16) holds one polynomial in the local
variable s = 16 q - o_j, with o_0 = 0 and o_j = j + 1/2 otherwise. For q < 12
the subtraction 16 q - o_j is exact in binary64, so s carries no rounding
error. The polynomial interpolates the function at the Chebyshev nodes of its
interval (values at 60 digits) and its coefficients are rounded to binary64.

For each interval the script estimates the following bounds relative to
the smallest value of the function on the interval (both functions decrease).
The working precision and small padding alone do not guarantee directed
rounding. Run tools/verify_short_force_tables.py to certify the bounds
independently with ball arithmetic.

  * the interpolation remainder, |f - p| <= 2 M_R ((b - a) / (4 R))^(n) with
    n = DEGREE + 1 nodes, where M_R bounds |f| on every circle of radius R
    about a point of [a, b] (Cauchy's estimate of f^(n) / n!). For g,
    |g(w)| <= exp(|w|^2 / 4) / (6 sqrt(pi)) term by term. For M, with
    Re w >= 0, |erfc(w / 2)| <= exp(-Re(w^2) / 4) because
    erfc(x + iy) = (2 / sqrt(pi)) int_0^inf exp(-(x + iy + t)^2) dt and
    erfc(x) <= exp(-x^2) for x >= 0, so
    |M(w)| <= exp(-Re(w^2) / 4) (1 + |w| / sqrt(pi)). R is chosen per
    interval to minimize the bound, with R <= a for M so that Re w >= 0;
  * the rounding of the coefficients, sum |c_k - fl(c_k)| h^k;
  * the rounding of Horner's scheme in binary64 under round to nearest,
    by the running bound B_k (1 - u) <= h B_(k+1) (1 + u) + u h Y_(k+1)
    + u Y_k, with Y_k = sum_(i >= k) |c_i| h^(i - k) and h = max |s|.

Run

    python3 tools/generate_short_force_tables.py > include/hyowon/gravity/short_force_tables.inc

Requires mpmath.
"""

import math
import sys
from fractions import Fraction

import mpmath as mp

mp.mp.dps = 60

PER_UNIT = 16        # intervals per unit of q
Q_SPLIT = 2          # g below, M from here
Q_MAX = 12           # the tables end here
DEGREE = 10          # polynomial degree on every interval
U = mp.mpf(2) ** -53

SQRT_PI = mp.sqrt(mp.pi)


def g(q):
    tau = q * q / 4
    total = mp.mpf(0)
    term = mp.mpf(1)  # (-tau)^k / k!
    k = 0
    while True:
        contribution = term / (2 * (2 * k + 3))
        total += contribution
        if abs(contribution) < mp.mpf(10) ** (-mp.mp.dps - 5):
            break
        k += 1
        term *= -tau / k
    return total / SQRT_PI


def multiplier(q):
    return mp.erfc(q / 2) + q / SQRT_PI * mp.exp(-q * q / 4)


def interval(j):
    a = mp.mpf(j) / PER_UNIT
    b = mp.mpf(j + 1) / PER_UNIT
    if j == 0:
        offset = mp.mpf(0)
    else:
        offset = mp.mpf(j) + mp.mpf(1) / 2
    return a, b, offset


def function_for(j):
    return g if j < Q_SPLIT * PER_UNIT else multiplier


def interpolant(j):
    """Monomial coefficients in s of the Chebyshev interpolant."""
    a, b, offset = interval(j)
    f = function_for(j)
    n = DEGREE + 1
    s_lo = a * PER_UNIT - offset
    s_hi = b * PER_UNIT - offset
    angles = [mp.pi * (i + mp.mpf(1) / 2) / n for i in range(n)]
    xs = [mp.cos(t) for t in angles]
    values = [f((offset + (s_lo + s_hi) / 2 + x * (s_hi - s_lo) / 2) / PER_UNIT)
              for x in xs]
    cheb = []
    for m in range(n):
        c = 2 * mp.fsum(v * mp.cos(m * t) for v, t in zip(values, angles)) / n
        cheb.append(c / 2 if m == 0 else c)
    # x = alpha s + beta maps [s_lo, s_hi] to [-1, 1].
    alpha = 2 / (s_hi - s_lo)
    beta = -(s_hi + s_lo) / (s_hi - s_lo)
    previous = [mp.mpf(1)]
    current = [beta, alpha]
    coefficients = [mp.mpf(0)] * n
    coefficients[0] += cheb[0]
    if n > 1:
        for k, c in enumerate(current):
            coefficients[k] += cheb[1] * c
    for m in range(2, n):
        following = [mp.mpf(0)] * (m + 1)
        for k, c in enumerate(current):
            following[k] += 2 * beta * c
            following[k + 1] += 2 * alpha * c
        for k, c in enumerate(previous):
            following[k] -= c
        previous, current = current, following
        for k, c in enumerate(current):
            coefficients[k] += cheb[m] * c
    return coefficients


def to_binary64(x):
    """The binary64 number nearest to x (Fraction rounds correctly)."""
    x = mp.mpf(x)
    man, exp = abs(x).man_exp  # man_exp drops the sign
    value = Fraction(int(man)) * (Fraction(2) ** int(exp))
    return float(-value if x < 0 else value)


def exact(value):
    return mp.mpf(Fraction(value).numerator) / Fraction(value).denominator


def circle_bound(j, radius):
    a, b, _ = interval(j)
    if j < Q_SPLIT * PER_UNIT:
        w = b + radius
        return mp.exp(w * w / 4) / (6 * SQRT_PI)
    # Smallest Re(w^2) on circles about xi >= a, which grows with xi.
    if a >= 2 * radius:
        lowest = (a - radius) ** 2
    else:
        lowest = a * a / 2 - radius * radius
    return mp.exp(-lowest / 4) * (1 + (b + radius) / SQRT_PI)


def remainder_bound(j):
    a, b, _ = interval(j)
    n = DEGREE + 1
    best = None
    limit = a if j >= Q_SPLIT * PER_UNIT else mp.mpf(8)
    steps = 400
    for i in range(1, steps + 1):
        radius = limit * i / steps
        value = 2 * circle_bound(j, radius) * ((b - a) / (4 * radius)) ** n
        if best is None or value < best:
            best = value
    return best


def horner_bound(coefficients, h):
    magnitudes = [abs(exact(c)) for c in coefficients]
    d = len(coefficients) - 1
    y = [mp.mpf(0)] * (d + 2)
    for k in range(d, -1, -1):
        y[k] = magnitudes[k] + h * y[k + 1]
    bound = mp.mpf(0)
    for k in range(d - 1, -1, -1):
        bound = (h * bound * (1 + U) + U * h * y[k + 1] + U * y[k]) / (1 - U)
    return bound


def smallest_value(j):
    _, b, _ = interval(j)
    return function_for(j)(b)


def build():
    rows = []
    for j in range(Q_MAX * PER_UNIT):
        coefficients = interpolant(j)
        rounded = [to_binary64(c) for c in coefficients]
        h = mp.mpf(1) if j == 0 else mp.mpf(1) / 2
        coefficient_error = mp.fsum(abs(c - exact(r)) * h ** k
                                    for k, (c, r) in enumerate(zip(coefficients, rounded)))
        total = remainder_bound(j) + coefficient_error + horner_bound(rounded, h)
        relative = total / smallest_value(j) * (1 + mp.mpf(10) ** -20)
        rows.append((j, rounded, relative))
    return rows


def round_up(x):
    value = to_binary64(x)
    if exact(value) < x:
        value = math.nextafter(value, math.inf)
    return value


def emit(rows, out=sys.stdout):
    def milliu(bound):
        # Rounded up, from the bound that the verifier certifies.
        return math.ceil(Fraction(round_up(bound)) * (1000 << 53)) / 1000

    worst_g = max(r[2] for r in rows if r[0] < Q_SPLIT * PER_UNIT)
    worst_m = max(r[2] for r in rows if r[0] >= Q_SPLIT * PER_UNIT)
    out.write("// Generated by tools/generate_short_force_tables.py; do not edit.\n")
    out.write("//\n")
    out.write(f"// {Q_MAX * PER_UNIT} intervals of width 1/{PER_UNIT} in q, degree {DEGREE}.\n")
    out.write(f"// g for q < {Q_SPLIT}, M from there to {Q_MAX}. Largest relative error bound,\n")
    out.write("// interpolation, coefficient rounding and Horner rounding together:\n")
    out.write(f"//   g: {milliu(worst_g):.3f} u, M: {milliu(worst_m):.3f} u, u = 2^-53.\n\n")
    out.write(f"inline constexpr int short_force_intervals_per_unit = {PER_UNIT};\n")
    out.write(f"inline constexpr int short_force_split_interval = {Q_SPLIT * PER_UNIT};\n")
    out.write(f"inline constexpr int short_force_interval_count = {Q_MAX * PER_UNIT};\n")
    out.write(f"inline constexpr int short_force_degree = {DEGREE};\n\n")
    out.write("// Coefficients of s^0 .. s^degree for each interval.\n")
    out.write("inline constexpr double short_force_coefficients"
              "[short_force_interval_count][short_force_degree + 1] = {\n")
    for j, rounded, _ in rows:
        out.write("    {")
        out.write(", ".join(r.hex() for r in rounded))
        out.write("},\n")
    out.write("};\n")


if __name__ == "__main__":
    emit(build())
