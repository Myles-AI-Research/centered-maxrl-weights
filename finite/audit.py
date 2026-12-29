"""Run all rational certificates and independent model checks.

Usage: python -B finite/audit.py
"""

from fractions import Fraction as F
from itertools import product
from math import lcm, prod

import certify
import risk
from certify import (D, HALF, N, RHO, RESCALE, basis, check_bias,
                     check_moment, moment_polynomials, moment_weight,
                     require, unpack)
from risk import check_risk, zero_weight


def enumerate_model(p, model):
    """Directly aggregate actual centered updates, grouped only after scoring."""
    q = 1 - p
    if model == "logit":
        g = q
    elif model == "extreme":
        g = min(F(1), q/p)
    else:
        require(model == "zero", "unknown model")
        g = F(0)
    atoms = []
    for reward, mass, mean in [(1, p, g), (0, q, -p*g/q)]:
        if model == "logit":
            atoms.append((reward, mean, mass))
        else:
            for score in (1, -1):
                prob = mass * (1 + score*mean) / 2
                if prob:
                    atoms.append((reward, F(score), prob))
    require(sum(s*w for r, s, w in atoms) == 0, "score not centered")
    require(sum(w for r, s, w in atoms) == 1, "bad law")

    # Clear denominators before enumerating to keep each inner step integral.
    den = lcm(*(x.denominator for _, s, w in atoms for x in (s, w)))
    atoms = [(r, int(den*s), int(den*w)) for r, s, w in atoms]
    first, second, raw = ([0]*(N+1) for _ in range(3))
    count = 0
    for group in product(atoms, repeat=N):
        k = sum(r for r, _, _ in group)
        wins = sum(r*s for r, s, _ in group)
        total = sum(s for _, s, _ in group)
        mass = prod(w for _, _, w in group)
        count += mass
        # Numerator over den*k*N for a_k=1. Set to zero when k=0.
        update = N*wins - k*total
        first[k] += mass*update
        second[k] += mass*update**2
        raw[k] += mass*wins
    require(count == den**N, "incomplete enumeration")
    require(second[0] == second[N] == 0, "unanimous group")
    require(F(raw[N], count*den*N) == g*p**N, "uncentered unanimity")
    for k in range(1, N):
        scale = den*k*N
        b = basis(k, p)
        require(F(first[k], count*scale) == g*b, "wrong multiplier")
        # Without centering the degree is n. This differs at k=1.
        uncentered = g*b*q*N/(N-k)
        require(F(raw[k], count*scale//N) == uncentered, "wrong raw mean")
        if k == 1 and g:
            require(uncentered != g*b, "test cannot distinguish n from n-1")
        if model == "extreme":
            w = moment_weight(k, p)
        elif model == "zero":
            w = zero_weight(k, p)
        else:
            w = q*b*F(N-k, N)
        require(F(second[k], count*scale**2) == w, "wrong second moment")


def check_coefficients():
    # At n distinct points per branch, compare each Bernstein vector
    # against the conditional formula. The cleared numerator has degree
    # <= d on each side, so these are also an interpolation check.
    for k in range(1, N):
        row = [F(j == k) for j in range(1, N)]
        low, high = moment_polynomials(row)
        for j in range(1, N+1):
            p = F(j, 2*N)
            for c, t in [(low, p), (high, 1-p)]:
                value = sum(z*basis(i, t) for i, z in enumerate(c))
                require(value == moment_weight(k, t), "wrong polynomial")


def logit(a, p):
    """Return squared bias and variance by direct reward-string summation."""
    q = 1 - p
    first, second = F(0), F(0)
    for r in product([0, 1], repeat=N):
        k = sum(r)
        scores = [x-p for x in r]
        update = F(0)
        if 0 < k < N:
            avg = sum(x*s for x, s in zip(r, scores))/k
            update = a[k-1]*(avg-sum(scores)/N)
        mass = p**k * q**(N-k)
        first += mass*update
        second += mass*update**2
    P = sum(x*basis(k, p) for k, x in enumerate(a, 1))
    require(first == q*P, "wrong logit mean")
    return (first-q)**2, second-first**2


def chebyshev():
    """Exact unrestricted table, using the Chebyshev recurrence."""
    z = [(1+RHO)/(1-RHO), F(-1)]
    u, v = [F(1)], z
    for _ in range(2, D+1):
        x, y = risk.product(z, v), risk.product([1, 1, 1], u)
        u, v = v, [2*s-t for s, t in zip(x, y)]
    a = [1-t/v[0] for t in v[1:]]
    require(1/v[0] == F(4782969, 234234011), "wrong Chebyshev bias")
    m = sum(x*x*moment_weight(k, F("0.43763953")) for k, x in enumerate(a, 1))
    require(m > F("12.24702801247"), "Chebyshev witness")
    check_moment(a, F("12.24702801248"))
    print("Chebyshev bias = 4782969/234234011, moment in (12.24702801247, 12.24702801248].")


def verify_extra_bounds():
    # For the two uncapped tables also bound their actual worst moments.
    for name, witness, lower in [
            ("nonnegative", "0.17712334", "2.92055216152"),
            ("signed", "0.43763953", "12.24702801247")]:
        a = unpack(name)[0]
        check_moment(a, F(lower)+F(1, 10**11))
        m = sum(x*x*moment_weight(k, F(witness)) for k, x in enumerate(a, 1))
        require(m > F(lower), "moment witness")
    # Capping only the second moment at its raw value need not cap risk.
    # The same witness, g=0, gives lower bounds for both variance and MSE.
    for name, witness, lower in [
            ("raw_cap", "0.13394185", "0.76760032162"),
            ("scale_cap", "0.13397669", "1.32498074768")]:
        a = unpack(name)[0]
        for variance in (True, False):
            check_risk(a, F(lower)+F(1, 10**11), variance)
        m = sum(x*x*zero_weight(k, F(witness)) for k, x in enumerate(a, 1))
        require(m > F(lower), "zero-mean witness")


def baseline_checks(one, pair):
    b = pair[-1]
    check_bias([RESCALE]*D, RESCALE-1)
    check_moment([RESCALE]*D, RESCALE**2 * certify.RAW_CAP)
    # Optimal one-hit-only multiplier, with a_2,...,a_7 fixed at one.
    x = F("1.894077227461457")
    A = 1 + D*(x-1)
    t = (A+D-1)/(D*A)
    first, second = basis(1, t), basis(1, RHO)
    lower = (first*(1-RHO)**D - second*(1-t)**D)/(first+second)
    require(lower > F("0.1456923929124"), "one-hit dual")
    check_bias([x]+[F(1)]*(D-1), F("0.1456923929125"))
    print("Optimal one-hit-only bias is in (0.1456923929124, 0.1456923929125].")
    # For two levels, include a third mass at p=1. Annihilate both
    # basis columns and attain the matching lower and upper bounds.
    t = RHO+(1-RHO)/D
    other = lambda p: sum(basis(k, p) for k in range(2, N))
    first, second = basis(1, t), basis(1, RHO)
    third = second*other(t) - first*other(RHO)
    require(third > 0 and (first-second+third)/(first+second+third) == 1-b,
            "two-level dual")
    c = [F(-1)] + [z-1 for z in pair]
    for branch in certify.split(certify.split(c, RHO)[1], F(1, D)):
        certify.enclose(branch, b-1, 1-b)
    print(f"Optimal two-level bias = {1-b}.")
    for a, witness, lower in [
            (one, "0.21051408", "1.96664534821"),
            (pair, "0.19177005", "2.08389919097")]:
        check_moment(a, F(lower)+F(1, 10**11))
        m = sum(x*x*moment_weight(k, F(witness)) for k, x in enumerate(a, 1))
        require(m > F(lower), "baseline moment witness")


def compare():
    # The fixed one-hit tweak has 1 + q^(d-1) (7.23p-1) as multiplier.
    one = [F("1.89")] + [F(1)]*(D-1)
    check_bias(one, F("0.147209157"))
    require((1-RHO)**(D-1)*(1-F("7.23")*RHO) == F("0.147209157"),
            "one-hit endpoint")
    c = (1 - F(1, D))**(D-1)
    b = 2*D*RHO/(2*D*RHO + (1-RHO)**D*c)
    pair = [b*(1+(1-RHO)/(D*RHO))]+[b]*(D-1)
    baseline_checks(one, pair)
    rows = {"raw": [F(1)]*D, "scale": [RESCALE]*D, "one": one, "pair": pair}
    rows.update({name: unpack(name)[0] for name, *_ in certify.CASES})
    rows.update({name: risk.weights(data) for name, _, data in risk.CASES})
    print("Logit at p=0.1. Displayed decimals are rounded for comparison.")
    print("Design             Bias^2          Variance         MSE        |P(.01)-1|   B")
    b0, v0 = logit(rows["raw"], RHO)
    require(b0+v0 == F("0.355623768"), "raw MSE")
    for name, a in rows.items():
        bias2, var = logit(a, RHO)
        if name == "one":
            require(bias2+var == F("0.572775941440125"), "one-hit MSE")
        err = abs(1-sum(x*basis(k, F(1, 100)) for k, x in enumerate(a, 1)))
        groups = "-"
        if name != "raw":
            # Average B independent, identically distributed updates.
            require(b0 > bias2, "no eventual logit crossover")
            groups = max(1, 1 + (var-v0)//(b0-bias2))
            require(bias2 + var/groups < b0 + v0/groups, "wrong crossover")
            if groups > 1:
                require(bias2 + var/(groups-1) >= b0 + v0/(groups-1),
                        "missed earlier crossover")
        out = "  ".join(f"{float(x):.12f}" for x in (bias2, var, bias2+var, err))
        print(f"{name:17}  {out}  {groups}")
    print("B is the first independent group count beating raw logit MSE at p=0.1.")


def check_rejections():
    # Corrupt a table or remove a dual node in memory. Restore every row.
    name = "cap_4"
    case = next(c for c in certify.CASES if c[0] == name)
    orig = certify.TABLES[name]
    corrupt = [((0,) + orig[0][1:],) + orig[1:],
               (orig[0], orig[1][1:], orig[2][1:], orig[3])]
    failures = ["endpoint violation on a subinterval", "sign mismatch at dual minimum"]
    for bad, expected in zip(corrupt, failures):
        try:
            certify.TABLES[name] = bad
            certify.certify(*case)
        except ValueError as error:
            require(str(error) == expected, "wrong rejection reason")
        else:
            raise ValueError("corrupt certificate passed")
        finally:
            certify.TABLES[name] = orig
    certify.certify(*case)


def main():
    certify.main()
    risk.main()
    chebyshev()
    check_coefficients()
    for p in [F(1, 100), RHO, HALF, F(4, 5)]:
        for model in ("logit", "extreme", "zero"):
            enumerate_model(p, model)
    verify_extra_bounds()
    compare()
    check_rejections()
    print("All exact checks passed. Both corruptions were rejected.")


if __name__ == "__main__":
    main()
