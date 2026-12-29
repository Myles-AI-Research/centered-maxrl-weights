# Finite certificates for eight attempts

For a fixed group of eight attempts and success probabilities of at least 0.1, the best nonnegative table still misses the target multiplier by more than 5% somewhere. A signed table can reach 5%. The least possible worst second moment of the update at that target lies in $(2.9446458453626,2.9446458453628]$.

Run the complete check from the repository root with Python 3.9 or later. It uses only the standard library.

```sh
python -B finite/audit.py
```

[certify.py](certify.py) checks the multiplier and second moment. [risk.py](risk.py) checks matched mean squared error (MSE) and variance budgets. [audit.py](audit.py) also enumerates rewards and scores directly, checks corrupted witnesses and prints examples. Only the displayed comparison decimals use floating point.

## Reading the tables

Each row supplies $a_1,\ldots,a_7$ in order of the number of successes. Return zero for zero or eight successes. Otherwise multiply the difference between the mean score on successes and the mean score on all eight runs by $a_k$. The following code runs from this directory.

```python
from certify import unpack
from risk import CASES, weights

a = unpack("cap_4")[0]
b = weights(next(data for name, _, data in CASES if name == "mse"))
print(a, b)  # exact fractions
```

The stored integers in [witnesses.py](witnesses.py) are divided by $10^{15}$. Risk rows in [risk.py](risk.py) use $10^{20}$. The proofs apply to the resulting exact rational tables. Re-rounding a tight design can violate a budget. The reported optimal values are **intervals**. The supplied rational designs achieve the upper endpoints or better.

## Model and risk

Let $B_k$ denote the degree-seven binomial mass and $P=\sum_{k=1}^7 a_k B_k$. We minimize $\sup_p |1-P(p)|$. Although $p=1$ is excluded, the supremum includes the continuous limit there. For each $p$, take the worst case over i.i.d. score/reward pairs with $|S|\le1$ and $\mathbb E S=0$. Write $q=1-p$, $g=\mathbb E[S\mid R=1]$, $h=-pg/q$, and $m=\min(1,q/p)$.

Condition on $k$ successes. After factoring out $a_k^2(8-k)^2/64$, the second moment is

$$
(g-h)^2+\operatorname{Var}(S\mid R=1)/k+\operatorname{Var}(S\mid R=0)/(8-k).
$$

For fixed means, conditional scores in $\{-1,1\}$ attain the largest variances $1-g^2$ and $1-h^2$. The resulting coefficient of $g^2$ is nonnegative because $q^2/k+p^2/(8-k)\le1$. Thus $g=m$ attains the largest second moment simultaneously in every count. Write it as $M=\sum w_k a_k^2$ with $w_k$ obtained by multiplying the preceding expression at $g=m$ by $(8-k)^2/64$ and the degree-eight binomial mass. At $g=0$ the corresponding second moment is $Z=\sum qB_k a_k^2/k$.

At fixed $p$ the largest variance and MSE are respectively

$$
\max\{Z,M-m^2P^2\},\qquad
\max\{Z,M+m^2(1-2P)\}.
$$

After maximizing the conditional variances, both objectives are affine in $g^2$, so these two endpoints suffice. Taking a maximum over $p$ gives each global budget. The worst case can occur where $g=0$, which rules out dividing the mean update by $g$ to define the multiplier.

## Why the checks cover the interval

The upper certificates use the convex hull of Bernstein coefficients on each subinterval. Split the risk formulas at $1/2$ and clear the positive denominator $p^2$ on the upper branch where needed. De Casteljau subdivision proves each bound on both children recursively. A failed endpoint or an unresolved interval causes rejection. No claim depends on the spacing of a search grid.

For a lower bound choose signed masses $\lambda_i$ at bias points $p_i$ with $\sum|\lambda_i|=1$ and nonnegative masses $u_j$ at moment points $t_j$. Put $b_k=\sum_i\lambda_i B_k(p_i)$ and $c_k=\sum_j u_j w_k(t_j)$. Any feasible table at cap $V$ satisfies

$$
\delta\ \ge\ \sum_i\lambda_i(1-P(p_i))+\sum_j u_j(M(t_j)-V)
=\sum_i\lambda_i-V\sum_j u_j+\sum_k(c_k a_k^2-b_k a_k).
$$

When $c_k>0$ the last summand is at least $-b_k^2/(4c_k)$ for signed tables. Use the positive part of $b_k$ in this lower bound for nonnegative tables. Without a cap, require $b_k=0$ for signed coefficients and $b_k\le0$ for nonnegative coefficients. The uncapped masses are computed by exact elimination. The inequality can also be inverted to lower-bound the budget needed for a specified bias.

For matched risk caps the same calculation uses an MSE witness at $p=0.1,g=1$ and one auxiliary witness at a second point. The first contributes the slack $M+1-2P-\text{cap}$. The auxiliary one uses either the second moment at $g=m$ or the variance or MSE at $g=0$. All these quadratics are diagonal. For the variance-only case the MSE multiplier is zero.

If $a_k b_k\le0$, the quadratic at that index is at least zero, improving the signed lower bound by $b_k^2/(4c_k)$. Wherever signs are printed, this improvement exceeds the entire certified gap for each index. Hence **every** optimizer has those signs. Optimizers exist since a cap at an interior point bounds the coefficient vector, and even without a cap seven distinct positive interpolation nodes bound each bias sublevel set.

## Comparing budgets

The all-ones table has worst second moment $71/64$, worst MSE $0.4970087$ and worst variance in $(0.4485773134038381929,0.4485773134038381930]$. The table below rounds the minimax biases. The checker gives brackets of width $10^{-13}$.

| Caps set to the all-ones worst cases | Minimax bias |
|---|---:|
| Second moment | 0.3540158064 |
| MSE | 0.4519415113 |
| MSE and second moment | 0.4622357969 |
| Variance, with or without second moment | 0.4774175649 |
| MSE and variance, with or without second moment | 0.4774685204 |

All minimizers in these rows have positive entries. The all-ones bias is 0.4782969. The caps compare separate global suprema and allow different worst cases. They do not imply pointwise dominance.

The row called `one` raises only $a_1$ to $1.89$, for bias $0.147209157$. Fully optimizing that single entry gives bias in $(0.1456923929124,0.1456923929125]$. The `pair` row optimizes $a_1$ and a common value for $a_2,\ldots,a_7$, giving bias $3486784401/29222503151$. For each lower bound the signed masses in [audit.py](audit.py) cancel every free coefficient.

The comparison in [audit.py](audit.py) fixes a binary logit score $S=R-p$ at $p=0.1$. It also reports the first group count $B$ for which averaging $B$ independent groups beats the all-ones MSE on the same $8B$ attempts. This is a frozen-policy calculation. It gives no training accuracy guarantee. The column at $p=0.01$ tests a success probability outside the design interval.

## Finding the witnesses

A numerical search sampled a coarse set of success probabilities, then refined likely tight constraints by solving for coefficients, dual masses and contact positions. Interior extrema satisfy a zero derivative unless they meet a branch boundary. These conditions were only a search aid. The rational witnesses and the inequalities above allow verification without the search software or its optimality tolerances.
