# Changelog

All notable changes to Cosmic Machine Lab. Versions follow
[Semantic Versioning](https://semver.org/): MAJOR for a change that invalidates
previously published results, MINOR for new experiments or capabilities,
PATCH for fixes that leave published numbers intact.

The version shown in the page header is derived from the latest git tag, so it
cannot drift from the code that was actually released.

## [1.2.0] — 2026-12-11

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
