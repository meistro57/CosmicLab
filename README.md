<p align="center">
  <img src="assets/cosmiclab-logo.svg" alt="CosmicLab — an observer within orbital rings" width="900">
</p>

<p align="center">
  <a href="https://meistro57.github.io/CosmicLab/"><img src="https://img.shields.io/badge/Live_lab-Explore_results-087f8c?style=flat-square" alt="Live lab"></a>
  <img src="https://img.shields.io/badge/Python-NumPy-3776AB?style=flat-square" alt="Python and NumPy">
  <img src="https://img.shields.io/badge/Research-Experimental-d97706?style=flat-square" alt="Experimental research">
</p>

# CosmicLab

**Cosmic Machine Laboratory** is an experimental research project exploring what an observer embedded inside a system can and cannot discover about it.

> How can an intelligence distinguish limitations of reality from limitations of its own means of investigating reality?

**[Open the live laboratory dashboard](https://meistro57.github.io/CosmicLab/)** · [Experiments](#experiments) · [Run it](#run-it) · [Scope](#scope)

## From philosophy to experiments

CosmicLab began with a simple question: what if the architecture of an observer shapes what it can know? Rather than relying solely on recorded human thought, we construct controlled environments, compare competing representations and measure the results against known ground truth.

The laboratory separates limits of observation from failures of inference. It also examines whether different encodings make the same underlying information easier or harder to learn.

| Research lane | Question | Status |
|---|---|---|
| E01 · Embedded Observer | Can an observer distinguish competing hidden worlds? | Implemented |
| S01 · Project Setun | Does binary or balanced ternary encoding change learning performance? | Implemented |
| S02 · Hybrid representations | Can multiple encodings improve discovery under matched resource budgets? | Proposed |

## The idea

Every simulated world comes with an answer key the investigator never sees. That lets every failure be pinned to its source:

| Outcome | Meaning |
|---|---|
| **Resolved** | The agent identified the true world with ≥95% confidence. |
| **Agent failure** | The truth was knowable, but the investigator didn't get there. That's a limit of method. |
| **Access limited** | Knowable in principle, but not with the actions this particular agent was allowed. A limit of the agent's access, not of the world. |
| **Proven equivalent** | An exact oracle shows no experiment through this sensor can *ever* tell, whatever actions you take. That's a limit of the world or its sensors. |

Equivalence is judged against the **full action set**, never against the policy under test. An agent that is only allowed to watch must not be credited with a proof that watching is all there is — that would collapse "reality limits" and "investigator limits" into the one bucket E01 exists to separate.

## Experiments

**E01 Embedded Observer.** Worlds are small hidden finite-state machines (actions in, a 2-bit observation out). For any pair of worlds and any sensor setup, a product-automaton search decides whether they can be told apart in principle, and finds the shortest experiment that proves it. Two agents are tested: an ideal Bayesian observer and a weaker frequency-counting heuristic. They work under three action policies (passive, random, designed) and two sensors (low bit only, full).

World pair types:
- `control_distinct`: unrelated worlds (positive control)
- `equivalent`: one hidden state split in two, so the insides differ but the behaviour is provably identical
- `passive_hidden`: differs only when you act ("poke")
- `sensor_hidden`: differs only in the high observation bit

**S01 Project Setun.** Binary (10-bit two's complement) vs balanced ternary (6 trits) over the same 729 integers, using the same learners (linear and MLP), seeds, splits and initialisation. A third encoding, `ternary_padded`, is balanced ternary zero-padded out to binary's 20 input columns. It is the equal-dimension control: if ternary's wins survive padding, they were never buying anything from the wider input. Tasks: `is_even`, `div_by_3`, `is_positive`, `middle_third`, and a `random_rule` null control. Predictions are fixed in the code before running, and misses are reported.

- H0: lossless recoding alone gives no intrinsic information advantage.
- H1: representation interacts with a constrained learner's inductive bias.

## Run it

```bash
pip install numpy
python3 cosmic_lab.py                # both experiments, 30 seeds
python3 cosmic_lab.py --seeds 100    # the published run
python3 cosmic_lab.py --only e01     # or s01
```

Results go to `results/`: `e01_runs.csv`, `s01_runs.csv`, `summary.json`, `summary.md`.

## View it locally

The dashboard (`index.html`) reads the four files in `results/` every time it loads, so new runs show up on refresh.

```bash
python3 -m http.server 8000
# open http://localhost:8000/
```

Browsers won't let a page opened by double-click read neighbouring files. If you open it that way, drag the four result files onto the page. Use `?dir=some/other/folder/` to point it at another run. The **Integrity** section recomputes `summary.json` from the raw CSVs and flags any mismatch.

## Research principles

- Preserve raw results, seeds and experimental conditions.
- Compare against positive and null controls.
- Distinguish information accessibility from inference accuracy.
- Report negative results and alternative explanations.
- Treat proposed experiments as proposals until implemented and tested.

## Scope

Simulation findings apply to the defined models, not automatically to our universe. This is an exploratory research harness, not an established theory.

*Nobody gets to choose the answer, including us.*
