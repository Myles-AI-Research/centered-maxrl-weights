"""Regression checks for the rare-event MSE refinement and broad-class optimum.

These are finite tests at selected probabilities. See the paper for proofs.
"""
from fractions import Fraction as Q
from math import comb


def conditional(n, p, g, floor):
    """Centered risk and moment, general linear risk, oracle centered lower bound."""
    q, d = 1-p, n-1
    z = -g*p/q
    slope = floor*(1-floor)/(1-2*floor+n*floor**2)
    centered = cost = broad = oracle = Q(0)
    for k in range(n+1):
        m = n-k
        f = comb(n, k)*p**k*q**m
        if k:
            broad += f*(1-g*g)/k
        else:
            broad += f*((-slope*n*z-g)**2+slope**2*n*(1-z*z))
        if k == 0 or k == n:
            centered += f*g*g
            oracle += f*g*g
            continue
        a = Q(1)
        if k == 2:
            a += Q(1, d)
        if k >= 3:
            a -= min(Q(1, 2), Q(3, d))
        mean = Q(m, n)*(g-z)
        second = Q(m, n)**2*((g-z)**2+(1-g*g)/k+(1-z*z)/m)
        cost += f*a*a*second
        centered += f*(a*a*second-2*g*a*mean+g*g)
        oracle += f*(g*g - (g*mean)**2/second)
    return centered, cost, broad, oracle


def main():
    tests = 0
    for n in (2, 3, 4, 5, 6, 7, 8, 10, 16, 32, 64):
        d = n-1
        for rho in (Q(1, 8*n), Q(1, 100*n), Q(1, 10000*n)):
            q0 = 1-rho
            general = q0**n*(1-2*rho)/(1-2*rho+n*rho**2)
            centered_lb = 1-d*(1-q0**n)/(n-2*rho)
            if not general < q0**n < centered_lb:
                raise ArithmeticError("Centering gap")
            target = Q(1, n)+Q(d, n)*(1-2*rho)*q0**(d-1)-Q(d-1, 2*n)*rho**2
            pts = [rho, 2*rho, 4*rho, Q(1, n), Q(2, n+1), Q(99, 100)]
            for p in pts + [Q(i, 20) for i in range(1, 20) if Q(i, 20) >= rho]:
                for g in (Q(0), min(Q(1), (1-p)/p)):
                    risk, cost, broad, oracle = conditional(n, p, g, rho)
                    if broad > general or cost > Q(n+1, n) or risk < oracle:
                        raise ArithmeticError((n, p, g, rho))
                    if d*rho <= Q(1, 100) and risk > target + 100*d*rho**3:
                        raise ArithmeticError("Centered risk regression")
                    if p == rho and g == 1:
                        if broad != general or oracle < centered_lb:
                            raise ArithmeticError("Endpoint")
                        if d*rho <= Q(1, 100) and abs(oracle-target) > 100*d*rho**3:
                            raise ArithmeticError("Expansion")
                    tests += 1
    print("Risk checks passed for", tests, "parameter combinations")


if __name__ == "__main__":
    main()
