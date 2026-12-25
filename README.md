<p align="center">
  <img src="assets/ticker.gif" alt="The research loop replayed from a real ledger: on the left a lab notebook fills with experiments, each with its hypothesis and a verdict chip (kept, dropped early, not significant, too small); on the right the paired seeds of the current experiment and the loop's best score so far" width="100%">
</p>

<h1 align="center">autoresearch-wireless-lab</h1>

<p align="center"><b>An autonomous research loop for wireless and optical communication models.<br>It proposes a change, re-runs it on several seeds, and keeps it only if a paired statistical test says it is really better.</b></p>

<p align="center">
  <img alt="tasks" src="https://img.shields.io/badge/tasks-OFDM%20%C2%B7%20AMC%20%C2%B7%20PAM4%20fibre-00b894">
  <img alt="hardware" src="https://img.shields.io/badge/runs%20on-CPU%20%C2%B7%20AMD%20ROCm%20%C2%B7%20CUDA-ff3d7f">
  <img alt="tests" src="https://img.shields.io/badge/tests-16%20passing-6a4ce2">
  <img alt="offline" src="https://img.shields.io/badge/needs-no%20API%20key-ffb000">
  <img alt="licence" src="https://img.shields.io/badge/licence-MIT-9c9c9c">
</p>

---

Autonomous research loops are simple and they work: change something, train, look at the number,
keep the change if the number got better, repeat all night. The weak step is *"if the number got
better"*. A model trained once, on one seed, gives one draw from a noisy distribution. Keep every
change that beats the current best's one lucky draw and the loop will, sooner or later, keep changes
that did nothing, and it will believe its own best score more than it should, because that score
is the luckiest draw it ever saw.

This repository is a research loop that refuses to be fooled by noise, tested on three
communication problems where that noise is real: estimating an OFDM channel from pilots, classifying
the modulation of short impaired radio bursts, and equalising a 56 GBd PAM4 signal after a short
optical fibre. And it measures, on held-out seeds no decision ever saw, how much the usual rule
fools itself and how much this one does.

<p align="center"><img src="assets/loop.svg" alt="The loop: propose a change, train candidate and current best on the same seeds, run a paired t-test in up to three looks, keep or discard; candidates not ahead after three seeds are dropped early" width="100%"></p>

## Contents

- [Results](#results)
- [The null test](#the-null-test)
- [How the loop decides](#how-the-loop-decides)
- [The three tasks](#the-three-tasks)
- [What the loop found](#what-the-loop-found)
- [CPU, AMD and NVIDIA](#cpu-amd-and-nvidia)
- [Run it, and add your own task](#run-it-and-add-your-own-task)
- [Reproduce every number](#reproduce-every-number)

## Results

Three tasks, three rules and the same research budget for each: 150 training runs on OFDM and
PAM4, 120 on modulation classification. There were 3 repetitions per task (2 for modulation
classification), each with its own seeds. Every score below is the loop's final best **re-trained
on 10 held-out seeds that no decision ever saw**.

| Task (start → classical reference) | single run | mean of 3 fixed seeds | paired test (this repo) |
|---|---:|---:|---:|
| OFDM, NMSE dB (start −5.98; LMMSE −13.96) | **−13.53** | −13.46 | −13.49 |
| PAM4, log10 BER (start −0.87; Volterra −2.65) | **−3.48** | −3.48 | −3.15 (−3.44, −3.45, **−2.56**) |
| Modulation, accuracy % (start 13.1; cumulants 24.6) | **53.7** | 42.5 | **17.3** |
| *how far the loop overstated its own best* | 0.02–0.04 dB · 0.09–0.15 dec · **1.7 points** | up to 0.14 dec · 0.7 points | ≤ 0.04 dB/dec · 0.05 points |

This is not the result I set out to show, and it is the honest one. **The paired test never fooled
itself, and it paid for that in speed.**

* **On OFDM the three rules tie.** All end within 0.07 dB of each other, which is below the
  task's 0.1 dB minimum effect. All end about 0.4 dB short of the LMMSE estimator that knows the
  average channel statistics.
* **On PAM4, two of the three paired-test runs matched the single-run rule** (−3.44 and −3.45
  against −3.48). The third stalled at −2.56: it wasted its early budget on proving small steps.
* **On modulation classification the paired test lost badly**, at 17% against 54%. The search
  starts on a plateau at chance level (12.5%), where almost every one-knob change does nothing
  measurable. The single-run rule keeps whatever drew a lucky number. On a plateau that amounts to
  a random walk, and the walk happened to carry it off the plateau within about 60 runs. The paired test
  refuses neutral moves by design, so it stayed close to the start.
* **The single-run rule overstates its results everywhere.** Its recorded best was better than the
  truth by 0.02–0.04 dB on OFDM, 0.09–0.15 decades of BER on PAM4 (three to five times the
  minimum effect) and 1.7 accuracy points on modulation. The paired test's recorded best was within
  0.04 of the truth, and it was never optimistic by more than that.

<p align="center"><img src="figures/progress.png" alt="Held-out score of each loop's current best against research budget for the three tasks and three keep rules" width="100%"></p>

Each curve is the held-out score of the loop's current best as the budget is spent. Where the
single-run rule is ahead, it is ahead early: it makes 119–149 decisions, against 15–101 for the
paired test, and on these small budgets the number of tries matters more than the care taken with
each one.

<p align="center"><img src="figures/optimism.png" alt="For each task and rule, the score the loop recorded for its final best minus that model's held-out score" width="90%"></p>

This chart shows each rule's final claim minus the truth, in each task's own units, with right
meaning too optimistic. The single-run rule sits right of zero on every task and every repetition:
its best score is, by construction, the luckiest draw it saw. Fixed seeds (`mean3`) are optimistic
on some runs and pessimistic on others, because the loop tunes to those three seeds. The paired
test sits on zero, apart from one modulation run whose recorded best is 0.8 points *below* the
truth.

## The null test

The cleanest way to check a keep/discard rule is to give it changes that are known to do nothing
and count how many it keeps. Here every proposal only changes `init_offset`, a knob that moves the
random initialisation and nothing else, starting from a decent OFDM model. Any kept change is a
false discovery by construction.

<p align="center"><img src="figures/null-test.png" alt="Null test: share of do-nothing changes kept by each rule, and the gap between the recorded best and the true score over the run" width="100%"></p>

| Rule | do-nothing changes kept | rate |
|---|---:|---:|
| single run | 10 of 357 | 2.8% |
| mean of 3 fixed seeds | 14 of 117 | 12.0% |
| **paired test** | **0 of 105** | **0%** |

Each of those kept changes is a false discovery that a real loop would write into its notebook
as a finding. The fixed-seed rule is the worst. Its seeds never change, so a change that happens
to suit those three seeds looks like a real improvement every time it is tested. The paired test
kept nothing.

## How the loop decides

Three rules, compared at equal compute (every training run counts against the same budget):

| Rule | Seeds per decision | Keeps the candidate when | Cost per decision |
|---|---|---|---|
| **single** (what most loops do) | 1 fresh seed for the candidate; the current best keeps the score of its own single run | its one score beats the best's one recorded score | 1 run |
| **mean3** | the same 3 seeds every time | its mean beats the best's mean on those 3 seeds | 3 runs (best is cached) |
| **gated** (this repository) | the next seeds of a rotating pool of 24; the current best is scored on exactly the same seeds (and cached) | a one-sided **paired t-test** passes **and** the mean gain is at least the task's minimum effect, in up to three looks (below) | 1, 3 or 11 candidate runs |

The gated rule takes up to three looks at a candidate, and stops at the first one that settles it:

| Look | Seeds | Dropped when | Kept when |
|---|---|---|---|
| 1. one seed (only after the loop has measured its own noise, σ) | 1 | more than 1 σ behind | more than 4 σ ahead (p ≈ 3·10⁻⁵) **and** gain ≥ minimum effect |
| 2. three seeds | 3 | not ahead by half the minimum effect | paired p < 0.01 **and** gain ≥ minimum effect |
| 3. eight more seeds | 8 | otherwise | paired p < 0.04 **and** gain ≥ minimum effect |

Why each part matters:

- **Paired seeds.** On the same seed, candidate and current best see the same training data, the
  same test data and the same initial weights. Most of the noise is shared and cancels in the
  difference, so a small real gain becomes visible with a handful of seeds.
- **A rotating seed pool, with the best's scores cached.** Consecutive decisions use different
  seeds, so no small fixed set gets tuned to (the trap `mean3` falls into). Because the pool is
  finite, the current best's score on each pool seed is computed once and reused; a decision then
  costs only the candidate's runs.
- **Splitting the 5% between the looks.** The three-seed look may keep a candidate at p < 0.01,
  the eleven-seed look at p < 0.04. Together they spend 0.05 of false-acceptance probability
  (Bonferroni), so looking twice does not quietly double the error rate. The one-seed keep at 4 σ
  adds about 3·10⁻⁵ more.
- **The one-seed look.** σ is the spread of paired differences around their mean, pooled from the
  loop's own earlier multi-seed decisions. Early in a search, when changes are large, many
  candidates are obviously worse (or obviously better) after one run, and the gate becomes nearly as
  cheap as the single rule. Late, when gains are small, the full paired test does the deciding.
- **Minimum effect.** A gain can be statistically real and still too small to care about
  (0.1 dB of NMSE, 0.3 points of accuracy, 0.03 decades of BER); those are not kept either.
- **Escalating the proposals.** After 6 rejections in a row, the proposer changes 2 or 3 knobs at
  once. A plateau where every single-knob step is too small to prove is the gated rule's natural
  failure mode; bolder steps get it off.

<p align="center"><img src="figures/decisions.png" alt="Donut chart of how the gated loop's decisions ended: dropped after three seeds, not significant, below the minimum effect, or kept" width="60%"></p>

Across all real searches the paired-test loop made 391 decisions. **275 (70%) were settled after
one candidate run**, because the candidate was clearly behind the current best on the first seed.
Another 51 were dropped after three seeds. Of the 52 kept changes, 30 were obvious after one seed,
13 after three and 9 needed all eleven. Only 13 decisions ended "not significant" or "below the
minimum effect" after a full test: those are the expensive ones the earlier looks exist to avoid.

## The three tasks

| Task | What is learned | Score | Classical reference (same held-out seeds) |
|---|---|---|---|
| **OFDM channel estimation** | an MLP from 16 pilot LS estimates (+ optionally the SNR) to the channel on 64 subcarriers; Rayleigh multipath whose delay spread changes every frame, SNR 0 to 25 dB | NMSE (dB), mean over 6 test SNRs | LS + linear interpolation −6.41 dB · LMMSE with average statistics −13.96 dB · genie LMMSE (knows each frame's delay spread) −14.27 dB |
| **Modulation classification** | a 1-D CNN on 128 I/Q samples, 8 classes (BPSK to 64QAM, PAM4, 2/4-FSK), with frequency offset, timing offset, multipath, −4 to 16 dB SNR | accuracy (%), mean over 6 test SNRs | nearest centroid on higher-order cumulants 24.6% · chance 12.5% |
| **PAM4 fibre equaliser** | an MLP on a window of received samples, 56 GBd PAM4 over 4 km of fibre with direct detection: power fading, square-law beating, modulator compression | log10 BER on 131,072 test symbols | linear FFE, 31 taps, least squares −2.19 · 2nd-order Volterra (31 + 9 taps) −2.65 |

Each `(configuration, seed)` is deterministic: the seed fixes the training data, the test data and
the initial weights, so any number in this README can be re-created exactly. The search space of
each task (widths, depths, activations, learning rates, epochs, batch sizes, weight decay, input
features, loss) is in its file under [`arwl/tasks/`](arwl/tasks).

## What the loop found

What the loops converged to (repetition 0; full configurations are in `results/search/*/*/rep*/final.json`):

* **OFDM.** Both rules moved from a 64-wide, one-layer MLP to a **residual MLP, 512 wide, SiLU,
  10 epochs, with the SNR as an extra input**. They differ only in depth (4 against 2) and batch
  size, a difference worth 0.03 dB on held-out seeds. Feeding the SNR was the most consistent
  win: the network can then choose how much to smooth, as LMMSE does.
* **PAM4.** Both rules arrived at a **21-tap window with 128-wide GELU layers** (2–3 deep) and 8
  epochs. The result beats the 2nd-order Volterra equaliser by about 0.8 decades of BER on the same
  held-out symbols. A wider window was the decisive change, because the fibre's dispersion spreads
  each symbol over many neighbours.
* **Modulation classification.** The single-run loop found a **3-layer CNN, 24 channels, kernel 7,
  with amplitude and phase-difference features** added to I/Q, at 54% accuracy. That is about
  twice the cumulant baseline across −4 to 16 dB SNR. The paired-test loop was still at one layer
  and raw I/Q when its budget ran out.

**When to use which.** If the search starts on a plateau, or the budget is a few dozen runs, a
loop that accepts lucky draws explores faster. Re-check its winner on fresh seeds before
believing its number, because that number is optimistic. If the loop runs long, the changes are
small, or what it writes down will be reported as findings, the paired test is the rule that will
not report noise as progress.

## CPU, AMD and NVIDIA

`arwl/device.py` picks the device: an AMD GPU through PyTorch's ROCm build (which answers to the
same `torch.cuda` API, told apart by `torch.version.hip`), an NVIDIA GPU through CUDA, or the CPU.

```bash
pip install torch --index-url https://download.pytorch.org/whl/rocm6.2   # AMD GPU (ROCm build)
pip install torch                                                        # CPU or NVIDIA
python3 -m arwl run --task ofdm --rule gated --budget 150 --device auto  # auto | cpu | gpu
```

Every result in this repository was produced on the CPU path (two cores, one PyTorch thread per
process, which also makes runs bit-for-bit repeatable). I did not have an AMD or NVIDIA GPU to run
the study on, so the GPU path is supported, not benchmarked here. On the CPU, the models are small
on purpose: one training run takes 1 to 10 seconds, so a 150-run search fits in minutes.

## Run it, and add your own task

```bash
pip install -r requirements.txt
python3 -m arwl run --task pam4 --rule gated --budget 150 --out runs/pam4
python3 -m arwl run --task ofdm --rule single --budget 150 --out runs/ofdm-single   # compare
```

Each run writes `ledger.jsonl` (one line per decision: the change, the hypothesis, the seeds, both
sides' scores, the p-value, the verdict), `runs.jsonl` (one line per training run) and
`checkpoints.json` (the current best re-trained on held-out seeds at fixed budgets).

A task is a search space and a function that trains one configuration on one seed:

```python
from arwl.tasks.base import Task

class MyLink(Task):
    def __init__(self):
        super().__init__(name="mylink", title="My VLC equaliser", metric="BER", higher_is_better=False,
                         min_effect=0.02, space={"width": [16, 32, 64], "lr": [1e-3, 3e-3]},
                         default={"width": 16, "lr": 1e-3})

    def run(self, cfg, seed, device=None) -> float:
        ...   # build data from the seed, train, return the score
```

The built-in proposer changes one knob at a time (two, one time in five; two or three after six
rejections in a row), never repeats a configuration, and writes down why. `arwl.proposer.LLMProposer` lets a language model suggest the
changes instead through any `complete(prompt) -> str` function you provide; it is optional, it was
not used for any result here, and the loop works fully offline without it.

## Reproduce every number

```bash
python3 -m pytest -q                       # 16 tests (statistics, proposer, loop, tasks)
python3 experiments/run_study.py           # null test + 3 tasks x 3 rules x repetitions (about 3 h on 2 cores)
python3 experiments/baselines.py           # classical references
python3 experiments/start_point.py         # the starting configurations
python3 experiments/make_figures.py
python3 demo/anim_ticker.py results/search/pam4/gated/rep0/ledger.jsonl pam4
```

## Licence

MIT
