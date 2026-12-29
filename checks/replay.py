"""Independent checks from ordered outcomes, with no floating-point tests."""

from fractions import Fraction as F
from itertools import product
from math import comb, lcm, prod
from design import block, design


def require(test):
    if not test:
        raise ArithmeticError("replay mismatch")


def B(d, p, a):
    return sum(comb(d, k)*p**k*(1-p)**(d-k)*a[k] for k in range(d+1))


def direct(n, atoms, a):
    """A common integer denominator for masses and another one for scores."""
    md = lcm(*(w.denominator for w, _, _ in atoms))
    sd = lcm(*(s.denominator for _, _, s in atoms))
    units = lcm(*range(1,n+1))*sd
    entries = [(int(w*md), r, int(s*sd)) for w,r,s in atoms]
    byk = [[0,0,0,0] for _ in range(n+1)]
    for path in product(entries, repeat=n):
        mass = prod(w for w,r,s in path)
        k = sum(r for w,r,s in path)
        hit = sum(r*s for w,r,s in path)*(units//sd//k) if k else 0
        avg = sum(s for w,r,s in path)*(units//sd//n)
        diff = (hit-avg) if k else 0
        if k in (0,n):
            require(diff == 0)
        for i,z in enumerate([1,hit,diff,diff*diff]):
            byk[k][i] += mass*z
    require(sum(m for m,_,_,_ in byk)==md**n)
    return tuple(sum(F(row[i], md**n * units**(2 if i==3 else 1)) *
                     a[k]**(2 if i==3 else 1) for k,row in enumerate(byk))
                 for i in (1,2,3))


def check_experiments():
    p, n = F(1,10), 8
    logit = [(p,1,1-p), (1-p,0,-p)]
    for w, ref in [(1, "0.355623768"), (F("1.89"), "0.572775941440125")]:
        a = [0,w] + [1]*6 + [911]
        raw, eg, eg2 = direct(n,logit,a)
        require(raw == (1-p)*B(n,p,a) and eg == (1-p)*B(n-1,p,a))
        require(raw != eg)
        require(eg2-2*(1-p)*eg+(1-p)**2 == F(ref))
        print("one-hit weight", w, "MSE", ref)
    for p in (F(1,100),F(1,10),F(1,2),F(7,8)):
        q = 1-p
        for D in [F(0),1/max(p,q),-1/(2*max(p,q))]:
            for u in (F(1), F(2,3)):
                g, h = u*q*D, -u*p*D
                atoms = [(rprob*(1+sgn*mu/u)/2, r, sgn*u)
                         for r,rprob,mu in [(1,p,g),(0,q,h)] for sgn in (-1,1)]
                n = 6
                a = [0,3,-2,1,0,2,99]
                raw, eg, eg2 = direct(n,atoms,a)
                require(raw == B(n,p,a)*g and eg == B(n-1,p,a)*g)
                truth = sum(comb(n,k)*p**k*q**(n-k)*(a[k]*F(n-k,n))**2 *
                            ((g-h)**2 + (u*u-g*g)/k + (u*u-h*h)/(n-k))
                            for k in range(1,n))
                require(truth == eg2)
    print("Ordered samples: raw and centered means, second moment, degenerate counts OK")


def check_design():
    for d in [1,2,5,7,16,30]:
        for r in (F(1,1000),F(1,8),F(9,10)):
            for m in sorted({1, (d+1)//2, d}):
                a, bias = block(d,r,m)
                h = d//m
                require(a[0]==0 and max(map(abs,a)) <= 6**m)
                for j in range(d+1):
                    p = r+(1-r)*F(j,d)
                    x = 2*((1-p)/(1-r))**h - 1
                    lo, hi = 1, x
                    for _ in range(1,m):
                        lo, hi = hi, 2*x*hi-lo
                    require(1-B(d,p,a)==bias*hi and abs(hi)<=1)
            for v in [F(0),F(1,10**40), F(1), F(4), F(10000)]:
                err, m, a = design(d+1,r,v)
                require(max(map(abs,a))**2*F(d+2,d+1) <= v)
                require(abs(1-B(d,r,a))==err)
    for d in (1000,10000):
        r = F(1,8)
        s = 1-F(1,2**d)
        cap = F(d+2,d+1)*s*s
        err, m, a = design(d+1,r,cap)
        require(m == 0 and a[1] <= s and 1-a[1] <= 2*(1-s))
        require(err <= 2*(1-s*(1-(1-r)**d)))
    print("Block construction: degree identities, zero and small budgets OK")


if __name__ == "__main__":
    check_experiments()
    check_design()
