# How many attempts does centered MaxRL need?

[English](README.md) · [简体中文](README.zh.md)

If a model solves a math problem just once in eight tries, should that rare success count more during training? **Positive** is a table that changes the size of the centered MaxRL update according to the number of correct attempts. It multiplies a one-hit group's update by about 2.51 and gives zero weight to groups with two or five hits. We designed it to reduce bias in one expected update. We then tested whether it helps a model solve more problems after training.

[Theory paper](paper/paper.pdf) · [Language model study](free-rollouts/manuscript/paper.pdf) · [Check the results](free-rollouts/README.md) · [Lean proofs](formal/README.md)

## What happened when the model wrote full solutions?

**We could not establish a stable advantage for Positive.** Qwen2.5-1.5B-Instruct generated up to eight solutions per problem. Pass@8 means at least one final answer was graded correct. Someone still has to identify it. For Positive, 93.75% of groups included a correct answer, while taking the most frequent readable answer gave 89.81%. Neither score checks each reasoning step.

We used **144 distinct held-out GSM8K problems**, each evaluated with six paired seeds. That gives 864 problem–seed pairs. We selected settings on separate development problems before scoring the held-out set.

| Comparison | Positive | Centered MaxRL | Positive minus MaxRL |
|---|---:|---:|---:|
| Primary Pass@8, each tuned for eight tries | 810/864 (93.75%) | 793/864 (91.78%) | +1.97 pp [−1.30, +5.24] |
| Diagnostic Pass@8, both at rate 0.0002 and temperature 0.55 | 810/864 | 810/864 | 0.00 pp |
| Coverage within 1,024 output tokens, tuned for eight tries | 88.06% | 85.17% | +2.89 pp [+0.17, +5.62] |
| Coverage within 1,024 output tokens, tuned for that allowance | 88.06% | 87.88% | +0.19 pp [−0.95, +1.33] |

The intervals are approximate simultaneous 95% bands in percentage points across 25 planned comparisons, pairing both questions and seeds and holding the development choices fixed. The primary band includes zero and the prespecified useful gain of three points. The data leave both possibilities open. We found no statistically supported reversal between one and eight attempts.

**Why check temperature?** Both methods chose learning rate 0.0002. On development, Positive covered 91 of 96 pairs at both temperatures, so the tie rule chose 0.55. MaxRL covered 88 at 0.55 and 91 at 0.90. Keeping the same trained MaxRL adapters and changing only decoding to 0.55 erased the observed 17-pair gap. Each method then covered five pairs the other missed. This diagnostic keeps the original primary comparison intact.

All four [matched settings](free-rollouts/reported/matched.csv) are shown below. Entries are descriptive differences in percentage points, Positive minus MaxRL.

| Learning rate | Temperature | Pass@1 | Pass@3 | Pass@8 | 1,024 tokens |
|---:|---:|---:|---:|---:|---:|
| 0.0002 | 0.55 | +0.12 | +0.03 | 0.00 | +0.19 |
| 0.0002 | 0.90 | +0.09 | +0.64 | +0.93 | +0.85 |
| 0.0008 | 0.55 | +0.59 | +0.18 | −0.58 | +0.16 |
| 0.0008 | 0.90 | −0.81 | +0.08 | +0.12 | +0.22 |

Under Pass@8 selection the frozen model reached 93.29% with temperature tuning alone. One, which only increases the weight for a lone hit, reached 92.82%. The BDRL8 objective control reached 92.01%. The trained methods used only eight or nine LoRA steps per fit. The model could finish freely or reach a 384-token cap. Truncation and malformed answers counted as failures. Changing the scoring format or cap can change the ranking. Pretraining exposure is unknown. These results concern this small model and training budget.

To recalculate the headline estimates with standard-library Python, run `python -B free-rollouts/check.py` from the root. The [supplement](free-rollouts/README.md) distinguishes checks on public aggregates from checks that require new generations.

## Exact group sizes for a single expected update

With eight tries on a hard question, a trainer often sees zero correct answers. It can make a rare success count for more. But how much more, and how noisy will training become?

Suppose the unknown success probability is at least 10%. We want each question's **expected update** to scale its log-success gradient within 5% of the intended amount. In the fixed-group model below, the exact minimum group sizes are

| Permitted weights | Attempts per question |
|---|---:|
| Unit weights | 30 |
| Best common scale | 24 |
| Nonnegative count table | 9 |
| Signed count table | 7 |
| Either table with worst update second moment at most 2 | 10 |

The counts measure the accuracy of a single expected update. They do not estimate how long a model will take to learn. Read the [paper](paper/paper.pdf) or inspect the [short exact check](checks/thresholds.py).

[MaxRL](https://proceedings.mlr.press/v306/tajwar26a.html) motivates the update. [Davis and Recht](https://arxiv.org/html/2510.13651v1) and [Zhang](https://arxiv.org/html/2612.14065v2) explain polynomial multipliers. [SERA](https://arxiv.org/html/2609.36552v1) gives the attenuation of the centered unit rule and reallocates samples. [RL2ML](https://arxiv.org/html/2605.30154v1) studies surrogate objectives with finite groups. We optimize the full count table with a constraint on the second moment of the **actual centered update**, derive its sharp worst score law, and give matching exponent bounds and finite rational certificates. The paper separates known polynomial tools from the new risk calculations.

## How to use a table

Freeze the policy for a group of $n$ independent attempts at one question. Each yields a binary reward and a scalar score, e.g. the derivative of log probability along one direction. The score has mean zero. For moment, variance and mean squared error (MSE) results its absolute value is at most one. The table may depend on $n$, a known floor $\rho$ for the probability of success and the cost cap. It cannot use the unknown probability or past results.

1. Let $k$ be the number of successes. Return zero if $k=0$ or $k=n$.
2. Subtract the mean score of all attempts from the mean score of the successes.
3. Multiply this difference by $a_k$. Average over questions, keeping the zero groups.

For example, the following nonnegative table works for $n=10$, $\rho=1/10$, error at most $0.04724$ and second moment at most 2. Use the listed hundredths exactly for the mathematical guarantee.

| Successes | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $100a_k$ | 204 | 82 | 27 | 106 | 218 | 0 | 104 | 120 | 96 |

Centering leaves degree $d=n-1$. Relative to the gradient of log success the multiplier is $\mathbb E[a_J]$ for $J$ binomial with $d$ trials and success probability $p$, with $a_0=0$. This definition also applies when the gradient vanishes. Without subtracting the group mean the degree can reach $n$. Subtracting it on all-failure groups changes the estimator too. No fixed finite table can guarantee worst multiplier error below one all the way down to arbitrarily small positive $p$.

## What the bounds say

Write $t=d\rho$ and $V_0=1+1/n$. For $0<\rho\le1/8$ and worst second moment cap $V\ge V_0$, nonnegative tables have optimal worst error $\exp[-\Theta(t)]$ even with no cap. For signed tables the negative log of optimal error has order

$$
\min(M,M^2),\qquad M=\min\left(d\sqrt{\rho},\sqrt{t(1+t+\log V)}\right).
$$

For $0<V<V_0$, put $s=\sqrt{V/V_0}$. The order in either class is $\min(st,-\log(1-s))$. These are exponent bounds up to universal factors. The paper also identifies when signs first help the leading term as success becomes rare, derives a second-order MSE adjustment and treats rules without centering.

At eight attempts and $\rho=0.1$, fixing the unit rule's worst second moment still permits a reduction in worst multiplier error from 0.47830 to 0.35402. Requiring the original worst variance and MSE as well leaves 0.47747. These are separate suprema across score laws. Even the simple change $a_1=1.89$ with all remaining entries one reduces the error to 0.14721 but raises single-group MSE from 0.35562 to 0.57278 for a binary logistic score at $p=0.1$. The [finite certificates](finite/README.md) cover the whole probability interval.

## Reproduce the mathematics

From the repository root use Python 3.11 or newer. The following checks use the standard library. Keep assertions enabled.

~~~sh
python -B checks/thresholds.py
python -B checks/replay.py
python -B checks/risks.py
python -B finite/audit.py
python -B checks/design.py 10 1/10 2 --exact
~~~

The first four commands check the minimum sizes, enumerate small update laws, test the general construction and rare-event risk formulas, verify the eight-attempt designs and reject damaged certificates. The last command takes group size, probability floor and moment cap. It searches a **conservative family** of scaled and blocked tables. Its cap test uses $(1+1/n)\max_k a_k^2$, so it may miss the sharper table above. It uses rational arithmetic and can become slow at large degrees. Use `--exact` before reusing any result near a boundary.

### Lean verification

*I need someone to Lean on*

Run these from the root with [Lean 4.33.1](https://github.com/leanprover/lean4/releases/tag/v4.33.1) on PATH. Only the standard library is imported. To choose an executable set `LEAN` to its absolute path.

~~~sh
python -B formal/check.py
python -B formal/check.py --negative
~~~

The [proof map](formal/README.md) lists the exact targets and gaps. The checker assembles the source fragments into a named file in a temporary directory, checks the axiom reports and removes that copy. The second run requires two specific type errors after a correct numerical control. The negative fragments are excluded from the positive build.

## Synthetic training experiments in v1.0.0

The [experiment protocol](bench/PROTOCOL.md) and [seed records](bench/results/test.csv) cover two synthetic shared-parameter policies with a rank verifier. We compare 13 methods, including a calibrated common scale, one-hit rules, historical SERA allocation and fixed RL2ML estimators. We match answer counts and tuning grids. These are single-action experiments, with no language model or external data.

On task B, the nonnegative minimax table raised test mean log success from −1.11775 to −0.75620 relative to unit weights, close to SERA at −0.75561. After separate tuning for single-answer accuracy it **lost** to unit weights on all 64 seeds, averaging 51.27% versus 63.19%. More hard questions were solved. Some probabilities fell below the design floor. In an exploratory follow-up, changing the parameter bounds even reversed a comparison at a fixed learning rate. These results leave the choice of training objective open.

With Python 3.13 and NumPy 2.3.2, use the following commands inside `bench`.

~~~sh
python -B checks.py
python -B experiment.py --report
python -B sensitivity.py --report
python -B fixed16.py --report
python -B replay.py
~~~

Omit `--report` on the three experiment commands to rerun the 511,180,800 action samples of the primary and follow-up comparisons and compare to the reference files. This excludes development pilots, tests and independent replays. Platform variation can affect discrete choices. The reported standard errors concern rollout seeds on fixed prompts only.

## Paper, provenance and license

The [English manuscript](paper/paper.tex) uses the official JMLR preprint style. See [build requirements and revision](paper/BUILD.md). Inside `paper`, with Tectonic and the listed Python packages installed, run

~~~sh
python -B fetch_style.py
python -B build.py
python -B check_pdf.py
python -B check_links.py
~~~

The first command downloads the pinned external style and verifies its SHA-256. Use `--local PATH` for a saved copy. To reproduce the build date set `SOURCE_DATE_EPOCH=1798572000` before compiling. The link audit checks internal destinations and external URI strings. It does not require network access.

This independent research release used AI assistance in developing the proofs, generating and auditing code, checking literature and drafting the manuscript. It has not undergone external peer review. Version v1.0.0 identifies the original study. Version v1.1.0 adds the [free-generation experiment](free-rollouts/README.md) with a second English preprint and aggregate results. File digests are in [SHA256SUMS](SHA256SUMS).

* Original Python code, executable examples and Lean sources are under the [MIT License](LICENSE). Retain the copyright and permission notices with copies or substantial portions.
* Original text, the manuscript including the PDF and tables, documentation and generated CSV records are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to the extent rights apply. Credit the project, link the source and license, keep existing notices and indicate changes.
* The [supplement template helpers](free-rollouts/manuscript/STYLE-LICENSE) retain their own MIT notice. The template helpers `paper/build.py` and `paper/check_pdf.py` and the underlying starter retain their [MIT notice](paper/STYLE-LICENSE). The official [JMLR style](https://github.com/JmlrOrg/jmlr-style-file/blob/f413f638b407af76074813f8f88a82a7a5a81e9d/jmlr2e.sty) is fetched separately. External works, fonts and dependencies retain their own terms. The grant covers only material we have the right to license.

Suggested attribution — *How Many Attempts Does Centered MaxRL Need? Minimax Bias and Update Noise*, Centered MaxRL Weights project, [v1.0.0](https://github.com/Myles-AI-Research/centered-maxrl-weights/tree/v1.0.0), 2026.

Suggested attribution for the supplement — *Do Centered MaxRL Weights Improve Eight-Try Math Coverage?*, Centered MaxRL Weights project, [v1.1.0](https://github.com/Myles-AI-Research/centered-maxrl-weights/tree/v1.1.0/free-rollouts), 2026.
