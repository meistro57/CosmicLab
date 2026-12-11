# CosmicLab

**Cosmic Machine Laboratory**: experiments on what an observer embedded inside a system can and can't find out about it.

> How can an intelligence distinguish limitations of reality from limitations of its own means of investigating reality?

Live results: **https://meistro57.github.io/CosmicLab/**

## The idea

Every simulated world comes with an answer key the investigator never sees. That lets every failure be pinned to its source:

| Outcome | Meaning |
|---|---|
| **Resolved** | The agent identified the true world with ≥95% confidence. |
| **Agent failure** | The truth was knowable, but the investigator didn't get there. That's a limit of method. |
| **Proven equivalent** | An exact oracle shows no experiment through this interface can ever tell. That's a limit of the world or its sensors. |

## Experiments

**E01 Embedded Observer.** Worlds are small hidden finite-state machines (actions in, a 2-bit observation out). For any pair of worlds and any sensor setup, a product-automaton search decides whether they can be told apart in principle, and finds the shortest experiment that proves it. Two agents are tested: an ideal Bayesian observer and a weaker frequency-counting heuristic. They work under three action policies (passive, random, designed) and two sensors (low bit only, full).

World pair types:
- `control_distinct`: unrelated worlds (positive control)
- `equivalent`: one hidden state split in two, so the insides differ but the behaviour is provably identical
- `passive_hidden`: differs only when you act ("poke")
- `sensor_hidden`: differs only in the high observation bit

**S01 Project Setun.** Binary (10-bit two's complement) vs balanced ternary (6 trits) over the same 729 integers, using the same learners (linear and MLP), seeds, splits and initialisation. Tasks: `is_even`, `div_by_3`, `is_positive`, `middle_third`, and a `random_rule` null control. Predictions are fixed in the code before running, and misses are reported.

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

## Scope

Simulation findings apply to the defined models, not automatically to our universe. This is an exploratory research harness, not an established theory.

*Nobody gets to choose the answer, including us.*
