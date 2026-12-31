# Does giving more weight to a lone success help a math solver?

[English overview](../README.md) · [简体中文](../README.zh.md) · [Paper](manuscript/paper.pdf) · [Protocol](PROTOCOL.md) · [All 25 contrasts](reported/contrasts.csv)

A model can generate the correct number in eight tries without knowing which answer to submit. Here we measure both eight-try coverage and a simple vote. The Positive table changes how strongly each group affects training. One correct response gets about 2.51 times the usual centered update. At two or five correct responses it gets zero.

Our primary comparison gave Positive **810** covered problem–seed pairs and centered MaxRL **793**. With the same learning rate and cooler decoding, both covered **810**. For a fixed 1,024-output-token target, tuning directly for that target gave a gap of **+0.19 percentage points** [−0.95, +1.33]. The primary Pass@8 gap of **+1.97** [−1.30, +5.24] remains inconclusive. This is a test of short training on one instruction model. It adds no mathematical claim to the [original paper](../paper/paper.pdf).

## What you can check without a GPU

Start inside `free-rollouts` in a fresh copy of the release. Use Python 3.11 or later, preserve line endings and keep assertions enabled. The following checks need only the standard library. The last command regenerates the figure source from the historical estimates.

~~~sh
python -B check.py
python -B tables.py
python -B draw.py
~~~

* [Histograms](reported/histograms.csv) give the number of problems with 0 through 8 hits for each method, setting and seed. For a problem with h hits, the fraction of k-subsets that miss is the number of k-subsets of the 8−h misses divided by the number of k-subsets of all eight. Subtract that fraction from one and average. This recovers every Pass@k point estimate at k = 1 through 8. The token metric in this file is a separate mean computed from ordered lengths and successes.
* [Development scores](reported/selection.json), [selected policies](reported/selected.csv), [all held settings](reported/held-grid.csv), [matched differences](reported/matched.csv) and [joint hit totals](reported/overlap.csv) show how choices affect results. The overlap rows identify the settings by their tuning objective or fixed rate and temperature. Every row measures **Pass@8 overlap**, including the row selected by token coverage. No question identifiers are included.
* [Contrasts](reported/contrasts.csv) give six paired seed differences, bootstrap standard errors and the shared critical value. The checker recomputes point estimates and interval endpoints using those inputs. Histograms alone do not preserve cross-method and cross-seed question pairings. Repeating the bootstrap, regrading solutions and auditing gradients require new records. The small reading audits in the paper refer to the original responses and cannot be repeated from aggregates.
* The table check verifies 129 entries against the [English source](manuscript/paper.tex). [Format diagnostics](reported/answers.csv), [development instability](reported/dev-stability.csv), [separate matched bands](reported/matched-bands.csv) and [additional cost analysis](reported/extra-cost.csv) support sensitivity checks. They do not replace the primary family. Rates in CSV are in millionths, temperatures in hundredths. The selection JSON uses actual values. Probabilities are fractions and contrasts are in percentage points.

## Design and limits

A training group contains eight fresh completions of the entire question at temperature 0.8. Each sequence can end naturally or run to 384 sampled tokens. The [judge](corpus.py) checks a final number. Truncations and format failures score zero. Positive, MaxRL, One and a single-budget BDRL8 objective control train rank-eight adapters in the last four blocks of Qwen2.5-1.5B-Instruct. [Engine](engine.py) and [training loop](run.py) implement the centered update. All-success and all-failure groups contribute zero and stay in the denominator. There is no length normalization. Clipping and AdamW can change the relation between the raw gradient and the parameter update.

We excluded the prior pilot rows, screened near duplicates against those rows and the official test split, and drew disjoint pools from the public training split. We used 48 development questions and 144 distinct held-out questions. We cannot rule out pretraining overlap. Each trainable method had the same two learning rates and two temperatures. The frozen model had both temperatures. Two development seeds chose settings separately for one try, eight tries and 1,024 output tokens. Six fresh paired seeds evaluated the same held-out questions. For the token measure, average over eight cyclic starts, with no credit for an unfinished final response. Up to eight attempts can fit. These rotations share a single observation.

[Estimation](metrics.py) uses 12,000 paired bootstrap draws across questions and seeds for the simultaneous family, conditional on development choices. The protocol predates held-out scoring. This was a local lock, with no external registration. The public version drops one obsolete administrative sentence at the end. All experimental instructions and all four locked Python files are unchanged. The original protocol SHA-256 was `cf05a52243e7890479faa42176e54dad4926f061a18d51dc9de489c0d25612ce` and the original lock SHA-256 was `9dc0456697987c38c19776bd2a6c848d40d6d2d7fd3d8b1b53fc588c128ab673`. The [public lock](lock.json) covers the distributed files. Its SHA-256 is `795327d116ff5999bdc73a2301dbc670d4ecb22e1aba37f8d6a2fb734aafb03b`.

## Run a new experiment

Use a fresh copy, separate from any earlier experiment. The following commands assume `free-rollouts` as the working directory. This step generates new data and requires compatible hardware. It is unnecessary for checking the published arithmetic.

1. Prepare a separate environment with NumPy, tokenizers, safetensors, Transformers and CUDA PyTorch. The original environment used Windows, Python 3.13.17, NumPy 2.3.2, tokenizers 0.21.4, safetensors 0.6.2, Transformers 4.55.4, torch 2.16.0+cu132 and driver 621.47 on an RTX 4060 Laptop GPU with 8 GiB. The trainer uses BF16, CUDA graphs and `nvidia-smi`. CPU analysis of new records uses NumPy and tokenizers. Set `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`.
2. Set the environment variable `MAXRL_ASSETS` to an absolute cache directory outside this checkout. [Asset verification](assets.py) lists names, hashes and URLs for [GSM8K](https://github.com/openai/grade-school-math/tree/3101c7d5072418e28b9008a6636bde82a006892c) and [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306). Review their terms. To reuse an identical tokenizer elsewhere set `MAXRL_TOKENIZER` to its file. Omit `--fetch` to check existing files offline. Omit `--weights` if checking only the split and judge.
3. Start with no `records` directory. The trainer yields if it detects a competing GPU process. Adding `--dev` to the training command stops after locking development choices. A file named `YIELD` requests a pause between jobs. Remove that file and repeat the command to resume completed fits and evaluations. An interrupted fit restarts.

~~~sh
python -B assets.py --fetch --weights
python -B corpus.py
python -B run.py
~~~

The full grid took roughly eight hours of measured jobs on the original device. There were 64 fits and 144 evaluation jobs, with 172,992 responses and 42,016,010 emitted tokens in total. Compare [stage totals](reported/aggregate.csv), [fit statistics](reported/fit-detail.csv) and [selected paths](reported/path-costs.csv). Each fit reserves a full batch before sampling under a 147,456-token ceiling. Actual lengths and unused allowances differ. The measurements do not establish a speedup.

After the entire grid finishes, run the commands below in order. Analysis reads the new `records` and writes `results`. The historical `reported` directory stays separate. Timing, sampled sequences and selected settings may differ. Keep detailed records, intermediate files and adapters private.

~~~sh
python -B analyze.py
python -B costs.py
python -B verify.py
python -B diagnostics.py
python -B histograms.py
python -B sensitivity.py
~~~

[Independent verification](verify.py) checks the split, prompt separation, grading, budgets, development selections, subset counts and paired bootstrap. [Replay](replay.py) is an additional GPU check. Run `python -B replay.py` on the same device and software stack as your own run. It requires exact sampled sequences for selected batches and compares first-step gradients against an independent construction. Numerical differences can break exact replay.

## Rebuild the supplement

Install Tectonic and the dependencies in [build instructions](manuscript/BUILD.md). From `manuscript` set `SOURCE_DATE_EPOCH=1798660800` for the recorded build date, then run

~~~sh
python -B fetch_style.py
python -B build.py
python -B check_pdf.py
python -B check_links.py
~~~

The first command verifies the pinned official JMLR style. Use `--local PATH` for an existing copy. The link checker checks citation targets and URI strings. The preprint uses the template independently of the journal.

## Attribution and scope

Cite *Do Centered MaxRL Weights Improve Eight-Try Math Coverage?*, Centered MaxRL Weights project, [v1.1.0](https://github.com/Myles-AI-Research/centered-maxrl-weights/tree/v1.1.0/free-rollouts), 2026. Original programs use [MIT](../LICENSE). Original text, tables, aggregate results, figures and the manuscript use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) to the extent rights apply. Keep notices, credit the source, link the license and identify changes. Template helpers retain their [MIT terms](manuscript/STYLE-LICENSE). The external style, fonts, dependencies, GSM8K and Qwen retain their respective terms. No questions, solutions, response tokens, per-question traces, adapters or upstream weights are distributed here. AI assisted research, code, analysis, checking and writing. This independent preprint has not been externally peer reviewed.
