# Cosmic Machine Lab — run report

seeds=100  e01: states=5, steps=60, noise=0.05  s01: rope=±0.01

## E01 Embedded Observer

Outcome = RESOLVED (agent got it) / AGENT_FAILURE (knowable, missed) / ACCESS_LIMITED (knowable, but not with the actions this agent was allowed) / PROVEN_EQUIVALENT (oracle: no experiment through this sensor can EVER tell). Equivalence is judged over the full action set, not the agent's policy.

The Bayes ideal observer's failure rate is the noise floor for each cell; **excess** is the part of a failure rate attributable to method. The `designed` policy is oracle-assisted (it is handed the shortest distinguishing experiment), so it is an upper bound, not a strategy an agent found.

| pair | agent | policy | sensor | knowable % | resolved % (95% CI) | agent fail % (95% CI) | excess vs ideal | proven equiv % | access limited % | overconfident on equiv % | Brier | median steps to 95% | min experiment len |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| control_distinct | bayes_ideal | designed | full | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.000 | 1.0 | 0.3 |
| control_distinct | bayes_ideal | designed | low_bit_only | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.000 | 1.0 | 0.5 |
| control_distinct | bayes_ideal | passive | full | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.000 | 1.0 | 0.3 |
| control_distinct | bayes_ideal | passive | low_bit_only | 100 | 99.0 [94.6, 99.8] | 1.0 [0.2, 5.4] | - | 0 | 0 | 0 | 0.003 | 1.0 | 0.6 |
| control_distinct | bayes_ideal | random | full | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.000 | 1.0 | 0.3 |
| control_distinct | bayes_ideal | random | low_bit_only | 100 | 99.0 [94.6, 99.8] | 1.0 [0.2, 5.4] | - | 0 | 0 | 0 | 0.003 | 1.0 | 0.5 |
| control_distinct | frequency_heuristic | designed | full | 100 | 97.0 [91.5, 99.0] | 3.0 [1.0, 8.5] | +3.0 | 0 | 0 | 0 | 0.026 | 1.0 | 0.3 |
| control_distinct | frequency_heuristic | designed | low_bit_only | 100 | 88.0 [80.2, 93.0] | 12.0 [7.0, 19.8] | +12.0 | 0 | 0 | 0 | 0.069 | 1.0 | 0.5 |
| control_distinct | frequency_heuristic | passive | full | 100 | 94.0 [87.5, 97.2] | 6.0 [2.8, 12.5] | +6.0 | 0 | 0 | 0 | 0.016 | 1.0 | 0.3 |
| control_distinct | frequency_heuristic | passive | low_bit_only | 100 | 88.0 [80.2, 93.0] | 12.0 [7.0, 19.8] | +11.0 | 0 | 0 | 0 | 0.049 | 1.0 | 0.6 |
| control_distinct | frequency_heuristic | random | full | 100 | 96.0 [90.2, 98.4] | 4.0 [1.6, 9.8] | +4.0 | 0 | 0 | 0 | 0.028 | 1.0 | 0.3 |
| control_distinct | frequency_heuristic | random | low_bit_only | 100 | 90.0 [82.6, 94.5] | 10.0 [5.5, 17.4] | +9.0 | 0 | 0 | 0 | 0.059 | 1.0 | 0.5 |
| equivalent | bayes_ideal | designed | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | bayes_ideal | designed | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | bayes_ideal | passive | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | bayes_ideal | passive | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | bayes_ideal | random | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | bayes_ideal | random | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | frequency_heuristic | designed | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | frequency_heuristic | designed | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | frequency_heuristic | passive | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | frequency_heuristic | passive | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | frequency_heuristic | random | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| equivalent | frequency_heuristic | random | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| passive_hidden | bayes_ideal | designed | full | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.000 | 3.0 | 2.3 |
| passive_hidden | bayes_ideal | designed | low_bit_only | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.000 | 3.0 | 2.5 |
| passive_hidden | bayes_ideal | passive | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 0 | 100 | 0 | 0.250 | - | - |
| passive_hidden | bayes_ideal | passive | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 0 | 100 | 0 | 0.250 | - | - |
| passive_hidden | bayes_ideal | random | full | 100 | 90.0 [82.6, 94.5] | 10.0 [5.5, 17.4] | - | 0 | 0 | 0 | 0.025 | 7.0 | 2.3 |
| passive_hidden | bayes_ideal | random | low_bit_only | 100 | 88.0 [80.2, 93.0] | 12.0 [7.0, 19.8] | - | 0 | 0 | 0 | 0.037 | 6.0 | 2.5 |
| passive_hidden | frequency_heuristic | designed | full | 100 | 79.0 [70.0, 85.8] | 21.0 [14.2, 30.0] | +21.0 | 0 | 0 | 0 | 0.060 | 3.0 | 2.3 |
| passive_hidden | frequency_heuristic | designed | low_bit_only | 100 | 72.0 [62.5, 79.9] | 28.0 [20.1, 37.5] | +28.0 | 0 | 0 | 0 | 0.087 | 3.0 | 2.5 |
| passive_hidden | frequency_heuristic | passive | full | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 0 | 100 | 0 | 0.250 | - | - |
| passive_hidden | frequency_heuristic | passive | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 0 | 100 | 0 | 0.250 | - | - |
| passive_hidden | frequency_heuristic | random | full | 100 | 72.0 [62.5, 79.9] | 28.0 [20.1, 37.5] | +18.0 | 0 | 0 | 0 | 0.056 | 7.5 | 2.3 |
| passive_hidden | frequency_heuristic | random | low_bit_only | 100 | 67.0 [57.3, 75.4] | 33.0 [24.6, 42.7] | +21.0 | 0 | 0 | 0 | 0.125 | 7.0 | 2.5 |
| sensor_hidden | bayes_ideal | designed | full | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.000 | 2.0 | 0.8 |
| sensor_hidden | bayes_ideal | designed | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| sensor_hidden | bayes_ideal | passive | full | 100 | 100.0 [96.3, 100.0] | 0.0 [0.0, 3.7] | - | 0 | 0 | 0 | 0.001 | 2.0 | 0.9 |
| sensor_hidden | bayes_ideal | passive | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| sensor_hidden | bayes_ideal | random | full | 100 | 99.0 [94.6, 99.8] | 1.0 [0.2, 5.4] | - | 0 | 0 | 0 | 0.003 | 2.0 | 0.8 |
| sensor_hidden | bayes_ideal | random | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | - | 100 | 0 | 0 | 0.250 | - | - |
| sensor_hidden | frequency_heuristic | designed | full | 100 | 87.0 [79.0, 92.2] | 13.0 [7.8, 21.0] | +13.0 | 0 | 0 | 0 | 0.036 | 2.0 | 0.8 |
| sensor_hidden | frequency_heuristic | designed | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| sensor_hidden | frequency_heuristic | passive | full | 100 | 75.0 [65.7, 82.5] | 25.0 [17.5, 34.3] | +25.0 | 0 | 0 | 0 | 0.072 | 2.0 | 0.9 |
| sensor_hidden | frequency_heuristic | passive | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |
| sensor_hidden | frequency_heuristic | random | full | 100 | 84.0 [75.6, 89.9] | 16.0 [10.1, 24.4] | +15.0 | 0 | 0 | 0 | 0.049 | 2.0 | 0.8 |
| sensor_hidden | frequency_heuristic | random | low_bit_only | 0 | 0.0 [0.0, 3.7] | 0.0 [0.0, 3.7] | +0.0 | 100 | 0 | 0 | 0.250 | - | - |

## S01 Project Setun — binary vs balanced ternary

Leakage canary (random-rule held-out accuracy ≈ 0.5 everywhere): **PASSED**

Held-out accuracy, mean over seeds. Differences are paired (same split, same init). Verdicts use a region of practical equivalence of ±0.01: a difference must clear it with its whole 95% CI to count. `shuffled` is the encoding-neutral reference (random lossless 10-bit code, no arithmetic structure).

| task | learner | n | binary | ternary | shuffled | T−B | 95% CI | verdict | CI-vs-0 rule | predicted | held? | Tpad−B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| div_by_3 | linear | 60 | 0.571 | 1.000 | 0.584 | +0.429 | [+0.422, +0.436] | ternary better | ternary better | ternary | held | +0.429 |
| div_by_3 | linear | 180 | 0.631 | 1.000 | 0.631 | +0.369 | [+0.364, +0.375] | ternary better | ternary better | ternary | held | +0.369 |
| div_by_3 | linear | 364 | 0.662 | 1.000 | 0.657 | +0.338 | [+0.335, +0.341] | ternary better | ternary better | ternary | held | +0.338 |
| div_by_3 | mlp | 60 | 0.528 | 1.000 | 0.561 | +0.472 | [+0.466, +0.479] | ternary better | ternary better | ternary | held | +0.472 |
| div_by_3 | mlp | 180 | 0.569 | 1.000 | 0.567 | +0.431 | [+0.416, +0.446] | ternary better | ternary better | ternary | held | +0.431 |
| div_by_3 | mlp | 364 | 0.736 | 1.000 | 0.569 | +0.264 | [+0.241, +0.287] | ternary better | ternary better | ternary | held | +0.264 |
| is_even | linear | 60 | 1.000 | 0.484 | 0.501 | -0.516 | [-0.520, -0.512] | binary better | binary better | binary | held | -0.516 |
| is_even | linear | 180 | 1.000 | 0.472 | 0.500 | -0.528 | [-0.531, -0.524] | binary better | binary better | binary | held | -0.528 |
| is_even | linear | 364 | 1.000 | 0.449 | 0.497 | -0.551 | [-0.554, -0.547] | binary better | binary better | binary | held | -0.551 |
| is_even | mlp | 60 | 1.000 | 0.471 | 0.501 | -0.529 | [-0.534, -0.525] | binary better | binary better | binary | held | -0.529 |
| is_even | mlp | 180 | 1.000 | 0.587 | 0.500 | -0.413 | [-0.430, -0.396] | binary better | binary better | binary | held | -0.416 |
| is_even | mlp | 364 | 1.000 | 0.794 | 0.498 | -0.206 | [-0.223, -0.190] | binary better | binary better | binary | held | -0.212 |
| is_positive | linear | 60 | 0.998 | 0.934 | 0.497 | -0.064 | [-0.070, -0.059] | binary better | binary better | tie | missed | -0.064 |
| is_positive | linear | 180 | 0.998 | 0.973 | 0.496 | -0.026 | [-0.028, -0.023] | binary better | binary better | tie | missed | -0.026 |
| is_positive | linear | 364 | 0.998 | 0.983 | 0.500 | -0.015 | [-0.017, -0.014] | binary better | binary better | tie | missed | -0.015 |
| is_positive | mlp | 60 | 0.998 | 0.940 | 0.498 | -0.058 | [-0.063, -0.053] | binary better | binary better | tie | missed | -0.058 |
| is_positive | mlp | 180 | 0.998 | 0.984 | 0.501 | -0.015 | [-0.017, -0.013] | binary better | binary better | tie | missed | -0.014 |
| is_positive | mlp | 364 | 0.998 | 0.992 | 0.502 | -0.006 | [-0.007, -0.005] | negligible difference | binary better | tie | held | -0.006 |
| middle_third | linear | 60 | 0.600 | 1.000 | 0.586 | +0.400 | [+0.387, +0.413] | ternary better | ternary better | ternary | held | +0.400 |
| middle_third | linear | 180 | 0.652 | 1.000 | 0.639 | +0.348 | [+0.340, +0.356] | ternary better | ternary better | ternary | held | +0.348 |
| middle_third | linear | 364 | 0.665 | 1.000 | 0.658 | +0.335 | [+0.332, +0.339] | ternary better | ternary better | ternary | held | +0.335 |
| middle_third | mlp | 60 | 0.953 | 1.000 | 0.561 | +0.047 | [+0.041, +0.054] | ternary better | ternary better | ternary | held | +0.047 |
| middle_third | mlp | 180 | 0.982 | 1.000 | 0.570 | +0.018 | [+0.017, +0.020] | ternary better | ternary better | ternary | held | +0.018 |
| middle_third | mlp | 364 | 0.988 | 1.000 | 0.569 | +0.012 | [+0.010, +0.013] | ternary better | ternary better | ternary | held | +0.012 |
| random_rule | linear | 60 | 0.502 | 0.502 | 0.501 | -0.001 | [-0.007, +0.006] | negligible difference | no clear difference | tie | held | -0.001 |
| random_rule | linear | 180 | 0.501 | 0.504 | 0.499 | +0.003 | [-0.003, +0.010] | undecided | no clear difference | tie | undecided | +0.003 |
| random_rule | linear | 364 | 0.498 | 0.500 | 0.498 | +0.003 | [-0.004, +0.009] | negligible difference | no clear difference | tie | held | +0.003 |
| random_rule | mlp | 60 | 0.498 | 0.502 | 0.498 | +0.005 | [-0.002, +0.012] | undecided | no clear difference | tie | undecided | +0.004 |
| random_rule | mlp | 180 | 0.497 | 0.498 | 0.501 | +0.001 | [-0.005, +0.008] | negligible difference | no clear difference | tie | held | -0.002 |
| random_rule | mlp | 364 | 0.499 | 0.499 | 0.500 | +0.000 | [-0.007, +0.007] | negligible difference | no clear difference | tie | held | +0.003 |
