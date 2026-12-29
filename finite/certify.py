"""Verify finite-group minimax brackets by rational arithmetic (standard library).

Run with python -B finite/certify.py. No numerical solver, external input,
network access, or floating-point comparison is needed. The companion audit
checks the score model and the moment polynomials against direct enumeration.
"""

from fractions import Fraction as F
from math import comb

from witnesses import SCALE, TABLES

N = 8
D = N - 1
RHO = F(1, 10)
HALF = F(1, 2)
RAW_CAP = F(71, 64)
RESCALE = 2 / (2 - (1 - RHO)**D)
UNIT = F(1, 10**13)

# Name, cap (None means no cap), require nonnegative coefficients,
# lower bound on optimal bias in units of 10^-13. The upper bound is
# one unit higher. For the last row also invert the certificate in V.
CASES = [
    ("cap_1", 1, False, 3866819893356),
    ("raw_cap", RAW_CAP, False, 3540158063720),
    ("scale_cap", RAW_CAP * RESCALE**2, False, 1511431641405),
    ("cap_2", 2, False, 1328481239720),
    ("nonnegative_2.9", F(29, 10), True, 513930756290),
    ("signed_2.9", F(29, 10), False, 512995804917),
    ("five_percent", F("2.9446458453628"), False, 499999999999),
    ("cap_3", 3, False, 485205099397),
    ("cap_4", 4, False, 358644419142),
    ("cap_8", 8, False, 241893324249),
    ("nonnegative", None, True, 508326898970),
    ("signed", None, False, 204196178837),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(name):
    """Return entries a_1 through a_7 and the dual data as rational lists."""
    data = TABLES[name]
    require(all(type(x) is int for row in data for x in row), "noninteger input")
    return tuple([F(x, SCALE) for x in row] for row in data)


def basis(k, p):
    return comb(D, k) * p**k * (1 - p)**(D - k)


def moment_weight(k, p):
    """Coefficient of a_k^2 for the pointwise worst bounded score."""
    q = 1 - p
    m = N - k
    g = min(F(1), q / p)
    h = -p * g / q
    factor = (g - h)**2 + (1 - g*g)/k + (1 - h*h)/m
    return comb(N, k) * p**k * q**m * F(m*m, N*N) * factor


def moment_polynomials(a):
    """Degree-d Bernstein vectors on the two sides of p=1/2.

    Low branch uses 2 B_{d,k}/n + d B_{d-1,k}/n. High branch uses
    C(n,k)(n-k)^2 [(k-1)p^(k-2) + 2p^(k-1)](1-p)^(n-k)/(n^2 k).
    Elevate terms of degree d-1 by multiplying by p+(1-p).
    """
    low = [F(0)] * N
    high = [F(0)] * N
    for k, x in enumerate(a, 1):
        low[k] += x*x * F(2 + D - k, N)
        if k < D:
            low[k+1] += x*x * F(k+1, N)
        h = x*x * F(comb(N, k)*(N-k)**2, N*N*k)
        high[k-1] += (k+1) * h / comb(D, k-1)
        if k > 1:
            high[k-2] += (k-1) * h / comb(D, k-2)
    return low, high


def split(c, t):
    """Bernstein coefficients for both subintervals, by de Casteljau."""
    left, right = [c[0]], [c[-1]]
    while len(c) > 1:
        c = [(1-t)*u + t*v for u, v in zip(c, c[1:])]
        left.append(c[0])
        right.append(c[-1])
    return left, right[::-1]


def enclose(c, lower, upper, depth=0):
    """Prove both inequalities on the whole interval, or fail closed."""
    if lower <= min(c) and max(c) <= upper:
        return
    require(lower <= c[0] <= upper and lower <= c[-1] <= upper,
            "endpoint violation on a subinterval")
    require(depth < 80, "subdivision limit reached without a proof")
    for half in split(c, HALF):
        enclose(half, lower, upper, depth + 1)


def check_bias(a, bound):
    c = [F(-1)] + [x - 1 for x in a]
    enclose(split(c, RHO)[1], -bound, bound)


def check_moment(a, cap):
    low, high = moment_polynomials(a)
    enclose(split(split(low, HALF)[0], RHO / HALF)[1], 0, cap)
    enclose(split(high, HALF)[1], 0, cap)


def uncapped_masses(a, points):
    """Set the first mass to one and annihilate the nonzero columns."""
    rows = [[basis(k, p) for p in points] for k, x in enumerate(a, 1) if x]
    require(len(rows) + 1 == len(points), "wrong number of interpolation points")
    for j in range(len(rows)):
        i = next(i for i in range(j, len(rows)) if rows[i][j+1])
        rows[i], rows[j] = rows[j], rows[i]
        rows[j] = [z / rows[j][j+1] for z in rows[j]]
        for i in range(len(rows)):
            if i != j:
                r = rows[i][j+1]
                rows[i] = [u - r*v for u, v in zip(rows[i], rows[j])]
    return [F(1)] + [-row[0] for row in rows]


def dual(name, nonnegative):
    """Certify bias >= alpha - beta * cap by weak duality.

    For signed masses l of total variation one, use sum l_i(1-P(p_i)).
    Add nonpositive moment slacks sum u_j(M(t_j)-cap), then minimize the
    resulting separable quadratic exactly. For capped signed problems also
    retain the gap needed to change the sign of any one coefficient.
    """
    a, points, masses, moments = unpack(name)
    require(points and all(RHO <= p <= 1 for p in points), "bad bias nodes")
    require(len(moments) % 2 == 0, "unpaired moment witness")
    mu = list(zip(moments[::2], moments[1::2]))
    require(all(RHO <= t < 1 and u > 0 for t, u in mu), "bad moment witness")
    if not mu:
        masses = uncapped_masses(a, points)
    norm = sum(map(abs, masses))
    require(norm > 0 and len(masses) == len(points), "bad bias masses")
    lam = [(p, z / norm) for p, z in zip(points, masses)]
    alpha = sum(z for _, z in lam)
    beta = sum(u for _, u in mu)
    gaps = []
    for k in range(1, N):
        b = sum(z * basis(k, p) for p, z in lam)
        if nonnegative:
            b = max(F(0), b)
        if mu:
            w = sum(u * moment_weight(k, t) for t, u in mu)
            require(w > 0, "zero quadratic coefficient")
            alpha -= b*b / (4*w)
            if not nonnegative:
                require(a[k-1]*b > 0, "sign mismatch at dual minimum")
                gaps.append(b*b / (4*w))
        else:
            require(b == 0, "unbounded dual infimum")
    return alpha, beta, gaps


def certify(name, cap, nonnegative, units):
    a = unpack(name)[0]
    require(len(a) == D, "wrong table length")
    require(not nonnegative or min(a) >= 0, "negative entry")
    lo, hi = units*UNIT, (units+1)*UNIT
    check_bias(a, hi)
    if cap is not None:
        check_moment(a, cap)
    alpha, beta, gaps = dual(name, nonnegative)
    require((cap is None) == (beta == 0), "inconsistent moment budget")
    lower = alpha - beta*(cap or 0)
    require(lo < lower <= hi, "dual lower bound failed")
    signs = ""
    if gaps:
        # Every signed minimizer has these strict signs. In particular a
        # positive pattern proves exact equality of the two optimal values.
        require(lower + min(gaps) > hi, "insufficient gap to certify signs")
        signs = "".join("+" if x > 0 else "-" for x in a)
    if name == "five_percent":
        require(hi == F(1, 20) and cap == F("2.9446458453628"), "wrong target")
        require((alpha - hi) / beta > F("2.9446458453626"), "inverse bound failed")
    return f"{name:17}  (0.{units:013}, 0.{units+1:013}]   {signs}"


def main():
    require(set(TABLES) == {row[0] for row in CASES}, "missing table")
    print("Design             Certified minimax bias interval      Forced signs")
    for row in CASES:
        print(certify(*row))
    print("Least signed moment cap at 5% bias lies in (2.9446458453626, 2.9446458453628].")
    print("No nonnegative table reaches 5% bias, even without a moment cap.")


if __name__ == "__main__":
    main()
