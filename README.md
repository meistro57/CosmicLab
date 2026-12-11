<p align="center">
  <img src="assets/cosmiclab-logo.svg" alt="CosmicLab — an observer within orbital rings" width="900">
</p>

<p align="center">
  <a href="https://meistro57.github.io/CosmicLab/"><img src="https://img.shields.io/badge/Live_lab-Explore_results-087f8c?style=flat-square" alt="Live lab"></a>
  <img src="https://img.shields.io/badge/Python-NumPy-3776AB?style=flat-square" alt="Python and NumPy">
  <img src="https://img.shields.io/badge/CUDA-Optional-76b900?style=flat-square" alt="Optional CUDA">
  <a href="https://github.com/meistro57/CosmicLab/releases"><img src="https://img.shields.io/github/v/tag/meistro57/CosmicLab?style=flat-square&label=Release" alt="Latest release tag"></a>
  <img src="https://img.shields.io/badge/Research-Experimental-d97706?style=flat-square" alt="Experimental research">
</p>

# CosmicLab

**Cosmic Machine Laboratory** is an experimental research project exploring what an observer embedded inside a system can and cannot discover about it.

> How can an intelligence distinguish limitations of reality from limitations of its own means of investigating reality?

**[Open the live laboratory dashboard](https://meistro57.github.io/CosmicLab/)** · [Experiments](#experiments) · [Run it](#run-it) · [Results](#published-results) · [Releases](https://github.com/meistro57/CosmicLab/releases) · [Scope](#scope)

## From philosophy to experiments

CosmicLab began with a simple question: what if the architecture of an observer shapes what it can know? Rather than relying solely on recorded human thought, we construct controlled environments, compare competing representations and measure the results against known ground truth.

The laboratory separates limits of observation from failures of inference. It also examines whether different encodings make the same underlying information easier or harder to learn.

| Research lane | Question | Status |
|---|---|---|
| E01 · Embedded Observer | Can an observer distinguish competing hidden worlds? | Implemented |
| S01 · Project Setun | Does binary or balanced ternary encoding change learning performance? | Implemented |
| S02 · Hybrid representations | Can multiple encodings improve discovery under matched resource budgets? | Proposed |

## Published results

The 100-seed benchmark contains **4,800 E01 runs and 12,000 S01 runs** (four encodings), and it passes the leakage canary. Raw records, aggregate summaries and the browser-side integrity checker are available in the [live dashboard](https://meistro57.github.io/CosmicLab/).

| Capability | Release |
|---|---|
| Exact finite-state distinguishability oracle and reproducible learning benchmark | v1.0.0 |
| Full-action equivalence verification, access-limited outcome and equal-width ternary control | v1.1.0 |
| Optional batched CUDA execution and recorded device provenance | v1.2.0 |
| Batched-path leak fixed, regression tests, leakage canary, encoding-neutral control, practical-equivalence verdicts, noise-floor-adjusted E01 failures | v2.0.0 |

> **Correction (v2.0.0).** The v1.2.0 batched/CUDA path reused seed 0's labels and test split for every seed, which leaked test data into training. Its CPU/GPU agreement claim is withdrawn, and any results produced with `--device cuda` before v2.0.0 are invalid. The published 100-seed results always came from the CPU reference path and are unaffected. `tests/test_harness.py` now checks that the two paths agree. See the [changelog](CHANGELOG.md).

## The idea

Every simulated world comes with an answer key the investigator never sees. That lets every failure be pinned to its source:

| Outcome | Meaning |
|---|---|
| **Resolved** | The agent identified the true world with ≥95% confidence. |
| **Agent failure** | The truth was knowable, but the investigator didn't get there. Part of any failure rate is sensor noise, so each cell also reports the Bayes ideal observer's rate (the noise floor) and the agent's **excess** over it. Only the excess is a limit of method. |
| **Access limited** | Knowable in principle, but not with the actions this particular agent was allowed. A limit of the agent's access, not of the world. |
| **Proven equivalent** | An exact oracle shows no experiment through this sensor can *ever* tell, whatever actions you take. That's a limit of the world or its sensors. |

Equivalence is judged against the **full action set**, never against the policy under test. An agent that is only allowed to watch must not be credited with a proof that watching is all there is — that would collapse "reality limits" and "investigator limits" into the one bucket E01 exists to separate.

## Experiments

**E01 Embedded Observer.** Worlds are small hidden finite-state machines (actions in, a 2-bit observation out). For any pair of worlds and any sensor setup, a product-automaton search decides whether they can be told apart in principle, and finds the shortest experiment that proves it. Two agents are tested: an ideal Bayesian observer and a weaker frequency-counting heuristic. They work under three action policies (passive, random, designed) and two sensors (low bit only, full). `designed` is oracle-assisted: it is handed the shortest distinguishing experiment, so it is an upper bound on what intervention can do, not a strategy an agent discovered.

World pair types:
- `control_distinct`: unrelated worlds (positive control)
- `equivalent`: one hidden state split in two, so the insides differ but the behaviour is provably identical
- `passive_hidden`: differs only when you act ("poke")
- `sensor_hidden`: differs only in the high observation bit

**S01 Project Setun.** Binary (10-bit two's complement) vs balanced ternary (6 trits) over the same 729 integers, using the same learners (linear and MLP), seeds, splits and initialisation. Two controls:
- `ternary_padded` is ternary plus two all-zero columns (20 inputs). All-zero columns get zero gradient, so this only rules out input *width*.
- `shuffled` is the **encoding-neutral reference**: each integer gets a random, distinct 10-bit code. It has the same width and information as binary but no arithmetic structure, so it shows what a learner gets from memorisation alone.

Verdicts use a region of practical equivalence (`--rope`, default ±0.01 accuracy). A difference counts only if its whole 95% CI clears it, because with thousands of seeds every interval is tiny and "excludes zero" stops meaning anything. Random-rule labels double as a **leakage canary**: held-out accuracy must sit at 0.5, or the run fails. Tasks: `is_even`, `div_by_3`, `is_positive`, `middle_third`, and a `random_rule` null control. Predictions are fixed in the code before running, and misses are reported.

- H0: lossless recoding alone gives no intrinsic information advantage.
- H1: representation interacts with a constrained learner's inductive bias.

## Run it

```bash
python3 -m pip install -r requirements.txt
python3 cosmic_lab.py                # both experiments, 30 seeds
python3 cosmic_lab.py --seeds 100    # the published run
python3 cosmic_lab.py --only e01     # or s01
python3 cosmic_lab.py --batched      # lockstep S01 path on CPU (faster)
python3 tests/test_harness.py        # regression tests (or: python3 -m pytest tests/)
```

For a compatible NVIDIA CUDA 12 environment, install the optional GPU dependencies and select CUDA explicitly:

```bash
python3 -m pip install -r requirements_GPU.txt
python3 cosmic_lab.py --only s01 --device cuda
```

CPU remains the default. See the [changelog](CHANGELOG.md) for CUDA dependency notes and benchmark limitations.

Results go to `results/`: `e01_runs.csv`, `s01_runs.csv`, `summary.json`, `summary.md`.

## View it locally

The dashboard (`index.html`) reads the four files in `results/` every time it loads, so new runs show up on refresh.

```bash
python3 -m http.server 8000
# open http://localhost:8000/
```

Browsers won't let a page opened by double-click read neighbouring files. If you open it that way, drag the four result files onto the page. Use `?dir=some/other/folder/` to point it at another run. The **Integrity** section recomputes `summary.json` from the raw CSVs and flags any mismatch.

## How to explore the laboratory

1. Open the [live dashboard](https://meistro57.github.io/CosmicLab/) and examine E01 outcomes by sensor, action policy and learner.
2. Compare S01 accuracy across number representations, including the padded ternary control and random-rule baseline.
3. Inspect the integrity section, raw CSVs and run provenance before drawing conclusions.
4. Reproduce a run locally, vary one experimental condition at a time, and report negative results as readily as positive ones.

## Next research questions

S02 is a proposal, not a published result: compare binary-only, ternary-only and hybrid representations using matched training data, parameter budgets and compute budgets. Include tasks favouring each encoding, mixed tasks and null controls. A learned fusion or gating mechanism must be tested against equally capable single-representation baselines.

A separate proposed extension investigates how new sensor access or interventions can resolve ambiguity without supplying the observer with the answer. The distinction between unknown, inaccessible and observationally equivalent remains central.

## Research principles

- Preserve raw results, seeds and experimental conditions.
- Compare against positive and null controls.
- Distinguish information accessibility from inference accuracy.
- Report negative results and alternative explanations.
- Treat proposed experiments as proposals until implemented and tested.

## Scope

Simulation findings apply to the defined models, not automatically to our universe. This is an exploratory research harness, not an established theory.

*Nobody gets to choose the answer, including us.*
