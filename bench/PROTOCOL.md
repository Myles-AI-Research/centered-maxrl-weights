# Rollout experiment

This experiment tests whether lower worst-case multiplier error carries over to training. The policies and tasks are synthetic. Each answer is one sampled action, checked by an exact rank verifier. The script uses the probabilities to sample, evaluate scores and audit the update. The learning rule sees the sampled scores and binary rewards. Only evaluation and rate selection use the sum of probabilities of correct actions.

## Fixed tasks and budgets

* **Conflict (A).** Choose the larger of two numbers on 28 prompts in every batch, and the smaller on four. One number is uniform on [0,.03], the other uniform on [.97,1], with random display order. The learner sees values but has no instruction feature. At value x the logit is wx. All prompts share w, projected onto [−log 9,log 9]. Both actions have probability at least .1. We deliberately start near the point of disagreement between the log objective and the centered update.
* **Instruction (B).** Choose either of the two largest of eight numbers on 24 prompts per batch, or either of the two smallest on eight. Values are independent uniform draws on [0,.95]. The logit at x is (w + ut)x where t is .25 for largest and −.25 for smallest. Both parameters are shared and projected to [−8,8]. This model can learn to use the instruction. Some probabilities of success fall below .1. We measure this explicitly. The score is (x − E[x])(1,t) with norm at most .95 times sqrt(1+.25²). In A we take t=0.
* Use fixed disjoint sets of 256 training, 256 development and 1,024 test prompts per task. Stratify every batch as above. Use the fixed training order for 12 epochs. PCG64 data seeds are 7101, 7102, 7103 for A and 7201, 7202, 7203 for B. There are no ties. Start (w,u)=(2.1,0). Ascend the batch average update by plain projected SGD with a constant rate. The diagnostics concern the raw update before multiplying by the rate and projecting.
* Each trajectory has 96 steps, with 32 candidate prompts and exactly 256 sampled and checked answers per step, totaling 24,576. Each prompt has eight answers under fixed allocation. The historical allocator may give a prompt none or between 2 and 32. It spends the same total and uses no extra pilot rollouts. All methods use the same stream of 256 independent uniforms per step for a given seed. SERA may map them to different prompts. All comparisons concern response count, with no claim of equal runtime.
* For each method and task use 13 rates 2^j for j from −8 through 4, with 16 common development rollout seeds 100 through 115. For the globally scaled baseline only, divide rates by its global multiplier, providing an exact control for effective step size. For each method choose the rate maximizing the final development mean log p averaged across seeds. Also make a separate choice maximizing development mean p. Break ties by smaller rate. Keep different RL2ML rows separate. We do not pick the best gamma. Report boundary choices without extrapolating to other rates. Also score the common initial model.
* Retrain the two selections separately from scratch, each using 64 common held-out rollout seeds 1000 through 1063. Charge both even if rates repeat. Test on new prompts only after selection. Cost per task and method is 208 development trajectories plus 128 evaluation trajectories, totaling 8,257,536 sampled answers. Exact evaluation needs no sampled answers. It evaluates all actions per prompt. This is a controlled diagnostic with direct access to the verifier on every possible answer.

Before testing, a pilot on the same development data used seven rates spaced by factors of four. Checking intermediate rates on seven rows changed several development rankings. We therefore refined the common grid above for every row before any test evaluation. The pilot provided no additional candidates beyond those in the common grid, apart from zero, which is excluded for all methods. Pilot costs are separate from the matched comparison. A two-epoch smoke test on four seeds per task and method used 425,984 responses. The common seven-rate pilot used 71,565,312. The additional 11-rate development check on MaxRL, V2, One, Joint, Positive, V4 and CV15 used 60,555,264. The zero-rate pilot still sampled and verified 5,505,024 responses, included in this total. All matched and follow-up trajectories plus pilots cost 643,727,360 responses before replay. Every final comparison reruns the full common selection.

## Methods

In centered rows a mixed group contributes the mean score among successes minus the mean over all answers, times a count weight. A homogeneous group contributes zero. Use the exact centered convention in [Tajwar et al., Algorithm 1 and the paragraph after Eq. 10](https://arxiv.org/html/2602.02710v1), omitting numerical stabilization. In particular, mask the control variate on all-failure groups. Compare the following rows separately.

1. MaxRL with unit weights.
2. Scale with common multiplier 2/(2 − .9⁷). Its learning rates are calibrated as above. The two trajectories should agree to rounding error. Raw estimator errors can differ.
3. One with weight 1.89 at exactly one success and 1 elsewhere.
4. Joint with weight 16β/7 at exactly one success and β elsewhere, where β=1.4/(1.4 + .9⁷(6/7)⁶).
5. The four fixed tables V2, Positive, V4 and Signed in the code, in that order. These are low-moment, nonnegative, higher-moment and unconstrained signed designs for n=8 and ρ=.1. No action probabilities enter the table.
6. SERA uses the centered unit update. Implement [Chen et al., Section 3 and Appendices C and D.1](https://arxiv.org/html/2609.36552v1) on this task with history only. In the first epoch use uniform counts. In later epochs freeze the estimates (.5+S)/(1+S+F) based on prior discounted counts. Discount S and F by .75 at each epoch boundary before adding that epoch's outcomes. Use threshold .05, a stable observability ranking, binary prefix search with fallback, bounded allocation, log bisection with 100 steps, one-increment completion by squared fidelity error and ties in original batch order. Divide the sum of retained group updates by 32, matching Eq. 43. This uses one on-policy update per batch. We have no length normalization, sequence model or PPO.
7. CV05, CV10 and CV15 follow [Zheng, Sections 3.2 and B.1](https://arxiv.org/html/2605.30154v1) with fixed gamma .5, 1 and 1.5. Each update is alpha(k) times the mean successful score, minus the mean score of the entire group. Alpha(8)=1 and alpha(k)/alpha(k+1)=(k+gamma)/(k+1) for k≥1. The successful term is zero at k=0, but the subtraction still applies. This point separates CV10 from centered MaxRL. Direct10 omits the subtraction at all counts. We use the fixed estimators, without the paper's outer controller.

## Measurements and interpretation

The primary comparison uses the log-tuned rate and final mean log p over test prompts. We report mean p (pass@1), mean of 1−(1−p)⁸, easy and hard pass@1 by instruction, and the fraction with p<.1. The separate pass@1 tuning shows the effect of changing the validation objective. Differences are paired across rollout seeds and summarized with standard errors, win counts, worst seeds and the range of differences after omitting any one seed. Variation covers rollout randomness on these fixed data only.

At each step audit the sampled update against the exact gradient of mean log p at that method's current parameters on the full candidate batch, including dropped prompts. Report the fraction with negative dot product, sampled squared error, squared conditional bias, trace of conditional covariance and their sum. Conditional moments integrate over fresh rollouts given the current batch, parameters and allocation. They do not include variability across training histories. We also evaluate the same initial batch at the same starting weights for all methods. These checks distinguish initial estimator behavior from behavior on different trajectories. Sparse or opposing gradients can make the direction sensitive even when absolute error is small.

We retain seed-level results, including losses and ties. No prompt, trajectory or failed method is removed for difficult examples. These experiments have very small policy classes and impose deliberate conflicts. They do not test language models, general reasoning improvements or a universal utility for log success.

## Post hoc sensitivity

In B several methods reached the limit on the instruction parameter. We therefore compare box radii 8 and 32 on the same fresh data for both radii, using data seeds 7211, 7212, 7213, development rollout seeds 200 through 215 and test rollout seeds 2000 through 2063. The protocol and methods above are unchanged except for this radius comparison and a third evaluation at the common fixed rate 2 (divided by the multiplier for Scale). The third evaluation tests sensitivity without method-specific rate selection. The radius and third rate were chosen after the primary results. We retain endpoint scores and the fraction of steps at either boundary for each parameter. The follow-up uses 400 trajectories per method and radius, including 208 for development, or 255,590,400 sampled answers in total.

After reviewing that comparison we added the other fixed-rate control, 16, because most methods selected the maximum allowed rate at radius 32. It uses exactly the same prompts and seeds at both radii. We ran it even when the same rate had already been selected. This adds 40,894,464 responses. These comparisons are exploratory and reuse the follow-up test set.

## Reproduction

Use Python 3.13 with NumPy 2.3.2, tested with CPython 3.13.17 on Windows x64, float64 on CPU. The code sets BLAS thread counts to one. From this directory run

~~~sh
python -B checks.py
python -B experiment.py --report
python -B sensitivity.py --report
python -B fixed16.py --report
python -B replay.py
~~~

The checks compare finite sums over answer multisets with the conditional moment code. The three reports summarize the supplied records. The independent replay uses the neighboring finite/witnesses.py file, checks the rate selections against the stored development grids, computes all endpoint metrics again from the reported parameters, and replays 160 selected trajectories using a separate implementation. The scalar SERA replay checks the full active set on the selected trajectories. The main checks exercise the prefix fallback separately.

To rerun every training trajectory in the matched comparisons and compare the output to the stored CSV files, run

~~~sh
python -B experiment.py
python -B sensitivity.py
python -B fixed16.py
~~~

These commands consume 511,180,800 one-action samples in total, excluding small checks and exploratory pilots. No model weights or datasets need to be downloaded. They use a relative tolerance of 1e−9 and absolute tolerance of 1e−11. Floating-point differences on another platform can alter a discrete allocation or sampled action. To inspect a different run, give any of these three scripts the option --save followed by a new directory. Each report accepts only the reference CSVs when run with --report. In the CSV files, hard and easy denote pass@1 by instruction, below denotes the fraction of test prompts with p below .1, and train_below denotes the corresponding fraction of training candidates. A positive opposed flag means a negative dot product with the full log gradient. The reported fractions average these flags over steps. A tie in the paired reports has absolute difference at most 1e−12.

## Selected outcomes

On the common first batch of A, the exact scalar gradient is −.009800. MaxRL averages +.035858 and Positive averages −.011536. Correcting this sign comes with higher batch MSE, .004719 for Positive versus .003006 for MaxRL. Joint has a mean of −.015470 and MSE .002530. See results/initial.csv for all rows. In B the log-tuned mean test log probabilities are −1.11775 for MaxRL, −.75798 for One, −.75620 for Positive and −.75561 for SERA. The pass@1-tuned comparison puts MaxRL at .63194 and Positive at .51271, with respective hard-prompt scores .02006 and .22493. The initial B test set includes 6.45% of prompts below the design floor.

The following matched-rate sensitivity uses the same new B prompts at both radii. Differences and standard errors are paired over 64 seeds.

| Radius | Rate | MaxRL pass@1 | Positive pass@1 | Difference | Standard error |
|---:|---:|---:|---:|---:|---:|
| 8 | 2 | .60004 | .50766 | −.09238 | .00095 |
| 32 | 2 | .60127 | .52830 | −.07297 | .00121 |
| 8 | 16 | .61160 | .51309 | −.09851 | .00424 |
| 32 | 16 | .70422 | .79328 | +.08907 | .00201 |

At rate 16 and radius 32 the V2 and CV15 rows also reach .79469 and .79450. Positive loses to MaxRL at seed 2020, with hard-prompt pass@1 only .00027. Several selected rates reach the search boundary. The comparisons test the stated grid, task and parameter box alone.
