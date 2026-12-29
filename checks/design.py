"""Exact, rate-optimal count tables. Uses only the Python standard library.

Example: python -B checks/design.py 129 1/100 1000000
Use the finite certificates for sharp small-group designs.
"""

from argparse import ArgumentParser
from fractions import Fraction as Q
from math import comb


def chebyshev(m, b):
    """Power coefficients of T_m(2 t / b - 1), divided by its value at 1."""
    prev, curr = [Q(1)], [Q(-1), 2 / b]
    for j in range(1, m):
        nxt = [Q(0)] * (j + 2)
        for i, c in enumerate(curr):
            nxt[i] -= 2*c
            nxt[i+1] += 4*c/b
        for i, c in enumerate(prev):
            nxt[i] -= c
        prev, curr = curr, nxt
    scale = sum(curr)
    return [c/scale for c in curr], 1 / scale


def block(d, rho, m):
    """Return a_0 through a_d and the exact uniform bias (q=1-p)."""
    if not 1 <= m <= d or not 0 < rho < 1:
        raise ValueError("require 1 <= m <= d, 0 < rho < 1")
    h = d // m
    coeff, bias = chebyshev(m, (1-rho)**h)
    # The conditional probability that the first h*i trials all fail,
    # given k successes among the d trials, is a hypergeometric ratio.
    terms = [(i*h, z/comb(d, i*h)) for i, z in enumerate(coeff)]
    table = [1 - sum(w*comb(d-k,j) for j,w in terms) for k in range(d+1)]
    return table, bias


def design(n, rho, cap):
    """Best bias in a certified subset, including the scaled unit table."""
    if n < 2 or not 0 < rho < 1 or cap < 0:
        raise ValueError("require n >= 2, 0 < rho < 1 and cap >= 0")
    d = n-1
    v0 = Q(n+1, n)
    # Round square roots down in relative units, also for very small caps.
    from math import isqrt
    ratio = cap/v0
    scale = 1 << (64 + max(0, ratio.denominator.bit_length() - ratio.numerator.bit_length())//2)
    c = min(Q(isqrt(int(ratio*scale**2)), scale), 2/(2-(1-rho)**d))
    # Preserve the scale of 1-sqrt(ratio) arbitrarily near the threshold.
    if ratio < 1:
        c = (ratio+c)/(1+c)
    best = (1-c*(1-(1-rho)**d), 0, [Q(0)] + [c]*d)
    if cap >= v0:
        for m in range(1, d+1):
            a, err = block(d, rho, m)
            if max(x*x for x in a)*v0 <= cap and err < best[0]:
                best = (err, m, a)
    return best


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("n", type=int)
    parser.add_argument("rho", type=Q)
    parser.add_argument("cap", type=Q)
    parser.add_argument("--exact", action="store_true")
    args = parser.parse_args()
    bias, m, a = design(args.n, args.rho, args.cap)
    show = str if args.exact else lambda x: format(float(x), ".12g")
    print("Degree of outer Chebyshev polynomial (0 for constant weights)", m)
    print("Uniform bias", show(bias))
    print("Certified moment upper bound", show(max(x*x for x in a)*Q(args.n+1,args.n)))
    print("Mixed counts, from k=1 through n-1")
    print(" ".join(map(show, a[1:])))
    if not args.exact:
        print("Rounded display. Use --exact for the certified rationals.")


if __name__ == "__main__":
    main()
