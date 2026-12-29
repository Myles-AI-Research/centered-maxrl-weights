"""Match the raw table's worst update MSE or variance, with optional other caps.

All design and risk certificates use exact arithmetic. The caps hold for
every p in [1/10,1) and every admissible bounded score. They compare global
suprema, so they need not improve every individual instance.
"""

from fractions import Fraction as F
from math import comb

from certify import (D, N, RHO, HALF, RAW_CAP, basis, check_bias,
                     check_moment, enclose, moment_polynomials,
                     moment_weight, require, split)

# The exact extremum for raw variance need not be rational. Use an upper
# bound to relax its dual constraint, and a lower bound to certify designs.
VAR_LO = F("0.4485773134038381929")
VAR_HI = F("0.4485773134038381930")
RAW_MSE = F("0.4970087")

# Entries in each row are a_1,...,a_7, l, u, v, t, p, scaled by 10^20.
# The bias witness puts masses (1-l,l) on (rho,p). The MSE witness has
# mass u at rho with g=1. The other contact t has multiplier v.
CASES = [
    ("mse", 4519415113206, (
        101468835929899857416, 113195011902232751510, 118126386835719086792,
        114444020340401963472, 99725414686420955840, 76413666935813375817,
        54805848867932028231, 2129030004737, 133221247360065514436,
        43055619233819332928, 18098551409576038091, 100000000000000000000)),
    ("mse+moment", 4622357968590, (
        100276791706471830653, 110832857603163992080, 110126296118138146678,
        76204827223030002025, 32439658639500129910, 21207188256481427100,
        122243299098679818737, 23374696072049256, 516436026593468618283,
        8049784992290147977, 35786804950653907799, 76599731094853872812)),
    ("variance", 4774175648605, (
        98433364907193548662, 108199982951930495410, 89201941622286542745,
        65373680539072032353, 45037064618832502683, 32523644246863411775,
        82962104015403670253, 171769727920821, 0,
        58248870320035598043, 16816636350054859673, 79236075279240282001)),
    ("mse+variance", 4774685204083, (
        98193078750678751066, 107898373424254234705, 93695830672707829811,
        72195878220014143929, 51336490055067595129, 35884543266617444815,
        67737246262344842336, 86179828219381, 12332720663627434935,
        57705973149956417442, 16977994940562787696, 84105080175034520298)),
]


def product(a, b):
    """Multiply univariate polynomials given in Bernstein form."""
    r, s = len(a)-1, len(b)-1
    c = [F(0)] * (r+s+1)
    for j, x in enumerate(a):
        for k, y in enumerate(b):
            c[j+k] += x*y * F(comb(r, j)*comb(s, k), comb(r+s, j+k))
    return c


def zero_weight(k, p):
    return (1-p)*basis(k, p)/k


def check_risk(a, cap, variance=False):
    """At fixed p, the worst case is at g=0 or |g|=min(1,(1-p)/p)."""
    p2, q2 = [0, 0, 1], [1, 0, 0]
    zero = product([0] + [x*x/k for k, x in enumerate(a, 1)], [1, 0])
    enclose(split(zero, RHO)[1], 0, cap)
    # At the other endpoint subtract g^2 P^2 for variance. For MSE add
    # g^2(1-2P). On p >= 1/2 multiply the entire inequality by p^2.
    P = [F(0)] + a
    if variance:
        correction = [-z for z in product(P, P)]
    else:
        correction = [1-2*z for z in P]
    low, high = moment_polynomials(a)
    for branch, m in enumerate([low, high]):
        gap = [z-cap for z in m]
        if variance:
            gap = product(gap, [1]*N)  # degree d to 2d
        adj = correction
        if branch:
            gap, adj = product(gap, p2), product(adj, q2)
        require(len(gap) == len(adj), "inconsistent polynomial degrees")
        c = split([x+y for x, y in zip(gap, adj)], HALF)[branch]
        if not branch:
            c = split(c, RHO / HALF)[1]
        enclose(c, min(c), 0)


def check_raw():
    a = [F(1)]*D
    check_moment(a, RAW_CAP)
    check_risk(a, RAW_MSE)
    check_risk(a, VAR_HI, variance=True)
    require(sum(moment_weight(k, HALF) for k in range(1, N)) == RAW_CAP,
            "raw moment contact")
    r = 1 + sum(moment_weight(k, RHO) - 2*basis(k, RHO) for k in range(1, N))
    require(r == RAW_MSE, "raw MSE contact")
    t = F("0.1677916298469643")
    require(sum(zero_weight(k, t) for k in range(1, N)) > VAR_LO,
            "raw variance witness")


def weights(row):
    return [F(x, 10**20) for x in row[:D]]


def certify(name, units, row):
    require(name in {"mse", "mse+moment", "variance", "mse+variance"}, "unknown risk")
    require(all(type(x) is int for x in row), "noninteger witness")
    a = weights(row)
    l, u, v, t, p = [F(x, 10**20) for x in row[D:]]
    require(0 < l < 1 and u >= 0 and v > 0, "invalid masses")
    require(RHO <= t < 1 and RHO <= p <= 1, "invalid points")
    lo, hi = F(units, 10**13), F(units+1, 10**13)
    check_bias(a, hi)
    if name == "variance":
        require(u == 0, "unexpected MSE constraint")
    else:
        check_risk(a, RAW_MSE)
    if name == "mse+moment":
        check_moment(a, RAW_CAP)
        weight, budget = moment_weight, RAW_CAP
    elif name in {"variance", "mse+variance"}:
        check_risk(a, VAR_LO, variance=True)
        check_moment(a, RAW_CAP)  # optional, available at the same bound
        weight, budget = zero_weight, VAR_HI
    else:
        weight, budget = zero_weight, RAW_MSE

    # Complete squares after adding u times the MSE slack at (rho,g=1)
    # and v times the auxiliary slack at t. For variance and MSE the
    # auxiliary point has g=0, making the quadratic diagonal.
    lower = 1 + u*(1 - RAW_MSE) - v*budget
    gaps = []
    for k in range(1, N):
        b = (1-l+2*u)*basis(k, RHO) + l*basis(k, p)
        w = u*moment_weight(k, RHO) + v*weight(k, t)
        require(w > 0 and b > 0 and a[k-1] > 0, "bad coefficient")
        gaps.append(b*b/(4*w))
    lower -= sum(gaps)
    require(lo < lower <= hi and lower + min(gaps) > hi, "bad dual gap")
    return f"{name:15}  (0.{units:013}, 0.{units+1:013}]   +++++++"


def main():
    check_raw()
    print("Raw worst second moment = 71/64, MSE = 0.4970087.")
    print("Raw worst variance is in (0.4485773134038381929, 0.4485773134038381930].")
    print("Matched caps     Certified minimax bias interval      Forced signs")
    for case in CASES:
        print(certify(*case))
    print("Adding the raw moment cap preserves both variance brackets.")


if __name__ == "__main__":
    main()
