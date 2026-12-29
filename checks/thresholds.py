"""Exact minimum group sizes at rho=.1 and 5% uniform multiplier error.

Independent interval check using the substitution p=(l+r*x)/(1+x).
The lower bound at n=8 uses the nonnegative dual in finite/certify.py.
"""

from fractions import Fraction as Q
from math import comb
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "finite"))
from certify import dual, require

R = Q(1,10)
E = Q(1,20)


def multiply(a,b):
    c = [Q(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):
            c[i+j] += x*y
    return c


def power(a,n):
    c = [Q(1)]
    for _ in range(n):
        c = multiply(c,a)
    return c


def piece(n, a, left, right, eps, cap):
    p = [left,right]
    q = [1-left,1-right]
    z = [Q(1),Q(1)]
    def term(i,j):
        return multiply(power(p,i),power(q,j))
    # Coefficients after clearing (1+x)^(n-1).
    P = [Q(0)]*n
    for k in range(1,n):
        for i,v in enumerate(term(k,n-1-k)):
            P[i] += comb(n-1,k)*a[k]*v
    if any(abs(P[i]-comb(n-1,i)) > eps*comb(n-1,i) for i in range(n)):
        return False
    if cap is None:
        return True
    # Multiply by max(p,1-p)^2 * (1+x)^(n+2) and expand
    # the two conditional-variance terms separately.
    m2 = power(q if right<=Q(1,2) else p,2)
    z2 = power(z,2)
    slack = [cap*v for v in multiply(m2,power(z,n))]
    for k in range(1,n):
        factor = [b+(m-u)/k+(m-v)/(n-k)
                  for b,m,u,v in zip(z2, m2, power(q,2), power(p,2))]
        for i,v in enumerate(multiply(term(k,n-k),factor)):
            slack[i] -= v*comb(n,k)*a[k]**2*Q(n-k,n)**2
    return min(slack)>=0


def check(n, entries, eps, cap=None):
    a = [Q(0)]+[Q(k,100) for k in entries]
    require(len(a)==n and min(a)>=0,"bad table")
    for i in range(10,100):
        require(piece(n,a,Q(i,100),Q(i+1,100),eps,cap),"subinterval failed")
    print("n", n, "nonnegative feasibility, bias <=", eps, "moment cap", cap)


def main():
    q = 1-R
    require(q**29 <= E < q**28, "unit threshold")
    require(q**23/(2-q**23) <= E < q**22/(2-q**22), "scale threshold")
    x = (1+R)/q
    a,b = 1,x
    for _ in range(5):
        a,b = b,2*x*b-a
    require(1/b <= E < 1/a, "Chebyshev threshold")
    alpha,beta,_ = dual("nonnegative",True)
    require(alpha>E and beta==0, "nonnegative n=8 obstruction")
    check(9,[245,0,49,253,0,106,117,97],Q("0.03624"))
    # At r=1/6 use success score 1 and failure mean -1/5.
    r = Q(1,6)
    bound = Q(0)
    for k in range(1,9):
        weight = (comb(9,k)*r**k*(1-r)**(9-k)*Q(9-k,9)**2 *
                  (Q(6,5)**2+Q(24,25)/(9-k)))
        basis = comb(8,k)*R**k*q**(8-k)
        bound += 2*basis**2/weight
    require(bound == Q(14899759557893966277603,17063293457031250000000)
            and bound<(1-E)**2, "two-point obstruction")
    print("n=9, cap=2 implies P(.1)^2 <=", bound)
    check(10,[204,82,27,106,218,0,104,120,96],Q("0.04724"),2)
    print("Minimum n: unit 30, scaled 24, positive cone 9, signed 7, cap 2 either 10")


if __name__ == "__main__":
    main()
