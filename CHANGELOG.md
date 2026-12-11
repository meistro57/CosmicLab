# Changelog

All notable changes to Cosmic Machine Lab. Versions follow
[Semantic Versioning](https://semver.org/): MAJOR for a change that invalidates
previously published results, MINOR for new experiments or capabilities,
PATCH for fixes that leave published numbers intact.

The version shown in the page header is derived from the latest git tag, so it
cannot drift from the code that was actually released.

## [2.0.0] — 2026-12-11

MAJOR because S01 verdict labels change meaning (see *Changed*). The
accuracies published in 1.1.0 are unaffected: the reference path draws the
same random streams and reproduces them exactly.

### Fixed
- **The batched S01 path leaked test data (affects 1.2.0, `--device cuda`).**
  `run_s01_batched` unpacked seed 0's labels and test split once and used them
  for every seed, then trained each seed on seed 0's labels at its own training
  indices. About half of seed 0's test points sit inside any other seed's
  training set, so the MLP memorised them. Symptom: random-rule held-out
  accuracy of ~0.70 when chance is 0.50 (seed 0 alone: 0.45). It also drew
  every MLP's initial weights from one shared stream instead of each seed's own.
  Every MLP number from a `--device cuda` run is invalid. Linear numbers were
  scored on the wrong test set too. The 1.2.0 claim that CPU and GPU agree
  (max difference 2.2e-16) is withdrawn: on 3 seeds, 132 of 270 cells disagreed.
  It held only for one seed, where seed 0's data is correct.
  The path is rewritten around `seed_plan()`, which both runners now share,
  and `mlp_init()`, the single place MLP weights are drawn.
- Dashboard: the S01 section threw on any encoding other than binary or
  ternary, so it broke as soon as `ternary_padded` rows were published.

### Added
- `tests/test_harness.py`: encodings are lossless, the oracle labels every pair
  type correctly and its shortest experiment really separates them, seeds get
  their own labels and disjoint splits, **the batched path reproduces the
  reference path**, and the canary catches a planted leak.
- **Leakage canary.** Random-rule labels are coin flips, so held-out accuracy
  must sit at 0.5 ± max(0.03, 4·SE) in every learner, encoding and size cell.
  It is recorded in `summary.json` (`canary`), shown in the report and the
  dashboard's Integrity section, and the run exits with code 2 if it fails.
- **`shuffled` encoding-neutral reference**, the control the Setun brief
  specified and v1 never built. Each integer gets a random, distinct 10-bit
  code, with the same 20 inputs and the same information as binary but no
  arithmetic structure. It measures what a learner gets from memorisation
  alone. `binary_minus_shuffled` and `ternary_minus_shuffled` report what each
  real encoding's structure adds on top.
- E01: Wilson 95% intervals on resolved and failure rates. Each cell also
  reports the Bayes ideal observer's failure rate on the same
  pair/policy/sensor (the noise floor) and the agent's **excess** over it.
  Only the excess is a failure of method.
- `--batched` runs the lockstep S01 path on CPU (numpy), and `--rope` sets
  the practical-equivalence margin.

### Changed
- **S01 verdicts use a region of practical equivalence (ROPE), default ±0.01
  accuracy.** At 2,000 seeds every confidence interval is a few thousandths
  wide, so "the CI excludes zero" called 0.3-point gaps significant. A
  difference now counts only if its whole 95% CI clears ±rope, a CI inside
  ±rope reads *negligible difference*, and anything else is *undecided*. The
  old rule is still reported as `verdict_ci_vs_zero`. The ROPE was chosen
  after seeing results, so the report shows predictions scored under both rules.
- Documented that `ternary_padded` is close to a no-op: all-zero columns get
  zero gradient, so it rules out input *width* and nothing more.
- Documented that the `designed` policy is oracle-assisted (it is handed the
  shortest distinguishing experiment). It is an upper bound, not a strategy.

## [1.2.0] — 2026-12-11

> **Withdrawn claim:** the CPU/GPU agreement reported below was wrong, because
> the batched path leaked test data. Fixed in 2.0.0.

### Added
- `--device cuda` flag runs S01 on a GPU by batching every seed in a cell
  into a single tensor. Results are numerically identical to the CPU path
  (max difference 2.2e-16) and the GPU/CPU summaries agree on all 30 S01
  cells. Measured on an RTX A5000 the speed-up is about **1.1x** — the
  workload is launch-bound, not math-bound, so the honest number is modest.
- `summary.json` now carries a `device` block recording the requested and
  active backend, device name, and measured wall time, so any performance
  claim in the write-up can be checked against the run that produced it.
- `requirements.txt` (CPU: numpy) and `requirements_GPU.txt`
  (numpy + `cupy-cuda12x[ctk]`).
- This changelog, and a version badge in the page header linking to it.

### Notes
- `[ctk]` is required on driver-only machines: without CUDA headers and
  cuBLAS from the wheels, CuPy fails at the first matmul with
  `No such file: libcublasLt.so.12`.
- CPU remains the default. This release changes no published result.

## [1.1.0] — 2026-12-11

### Added
- Equal-width control: `ternary_padded` encodes balanced ternary zero-padded
  to the binary baseline's 20 columns, separating "ternary is a better
  representation" from "ternary was being handed a narrower input".
- Fourth outcome, `ACCESS_LIMITED`: the true worlds differ, but no action
  available to the agent's policy can separate them. This is distinct from
  `PROVEN_EQUIVALENT`, which now means genuinely equivalent worlds.
- Project Setun history popout on the dashboard.

### Fixed
- The equivalence verifier was handed only the policy's allowed actions, so a
  passive agent could "prove" two different worlds equivalent by failing to
  reach the difference. It is now given the full action set and reports
  `ACCESS_LIMITED` when the truth is unreachable rather than provable.

### Changed
- Results regenerated at 100 seeds with the corrected verifier: E01 4,800
  rows, S01 9,000 rows. The `pct_overconfident_on_equivalent` figure is
  keyed off true equivalence, not policy-limited equivalence.

## [1.0.0] — 2026-12-11

### Added
- E01 embedded-observer experiment and S01 Project Setun binary-vs-balanced-
  ternary experiment, with an exact oracle used to label every world pair.
- 100-seed results with CSV provenance and per-cell summaries.
- Static GitHub Pages dashboard that reads `results/` and recomputes the
  summary in the browser against `summary.json`.
