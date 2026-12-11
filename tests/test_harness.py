"""
Regression tests for the Cosmic Machine Lab harness.

    python3 -m pytest tests/        # or:  python3 tests/test_harness.py

These guard the claims the published results rest on:
  * the encodings are lossless,
  * the oracle labels world pairs correctly,
  * the batched (GPU-capable) S01 path reproduces the reference path,
  * nothing leaks test data into training (random-rule canary).
The batched-vs-reference test exists because v1.2.0 shipped a batched path
that reused seed 0's labels and test split for every seed.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import cosmic_lab as cl  # noqa: E402

cl.setup_device("cpu")


def test_encodings_lossless():
    assert cl.self_test_encodings()
    for s in cl.SCHEMES:
        X = cl.get_X(s, 0)
        assert len({r.tobytes() for r in X}) == len(cl.RANGE), s


def test_oracle_labels_pairs():
    full = cl.SENSORS["full"]
    low = cl.SENSORS["low_bit_only"]
    for seed in range(20):
        rng = np.random.default_rng([seed, 99])
        a, b = cl.pair_equivalent(rng, 5)
        assert not cl.oracle(a, b, (0, 1), full)[0], "split-state twins must be equivalent"
        a, b = cl.pair_passive_hidden(rng, 5)
        assert not cl.oracle(a, b, (0,), full)[0] and cl.oracle(a, b, (0, 1), low)[0]
        a, b = cl.pair_sensor_hidden(rng, 5)
        assert not cl.oracle(a, b, (0, 1), low)[0] and cl.oracle(a, b, (0,), full)[0]


def test_oracle_plan_actually_separates():
    """The shortest experiment the oracle returns must really make outputs differ."""
    for seed in range(20):
        a, b = cl.pair_passive_hidden(np.random.default_rng([seed, 5]), 5)
        ok, plan = cl.oracle(a, b, (0, 1), cl.SENSORS["full"])
        assert ok
        sa, sb = a.start, b.start
        for act in plan:
            sa, sb = a.delta[sa, act], b.delta[sb, act]
        assert a.out[sa] != b.out[sb]


def _key(r):
    return (r["seed"], r["task"], r["n_train"], r["learner"], r["encoding"])


def test_batched_matches_reference():
    ref = cl.run_s01(2, sample_sizes=(60,), seed_start=3)
    bat = cl.run_s01_batched(2, sample_sizes=(60,), seed_start=3)
    assert [_key(r) for r in ref] == [_key(r) for r in bat], "row order/coverage differs"
    worst = max(abs(a["test_acc"] - b["test_acc"]) for a, b in zip(ref, bat))
    # identical maths; allow at most one held-out point flipping on float rounding
    assert worst <= 1 / len(cl.seed_plan(0)["test_idx"]) + 1e-12, worst


def test_seeds_get_their_own_labels_and_splits():
    p0, p1 = cl.seed_plan(0), cl.seed_plan(1)
    assert not np.array_equal(p0["test_idx"], p1["test_idx"])
    assert not np.array_equal(p0["labels"]["random_rule"], p1["labels"]["random_rule"])
    for p in (p0, p1):
        for tr in p["train_idx"].values():
            assert not set(tr) & set(p["test_idx"]), "train/test overlap"


def test_leakage_canary_catches_a_leak():
    clean = [{"task": "random_rule", "learner": "mlp", "encoding": "binary", "n_train": 364,
              "test_acc": 0.5 + d} for d in (-0.02, 0.01, 0.0, 0.015, -0.01)]
    leaky = [dict(r, test_acc=0.72) for r in clean]
    assert cl.leakage_canary(clean)["passed"]
    assert not cl.leakage_canary(leaky)["passed"]


def test_prior_canary_catches_the_imbalance_lens_error():
    """
    The leakage canary was balanced by construction, so it could pass while the
    table read every accuracy against 0.5 on tasks whose prior is 0.667. This
    test pins the gate that covers that class of error, and -- more importantly
    -- pins that the gate can actually FAIL: prior_canary_selftest mutates real
    rows three ways and requires a failure from each.
    """
    tasks = cl.make_tasks(np.random.default_rng(0))
    assert "labels_p25" in tasks, "imbalanced null task missing from make_tasks"
    y = np.array([tasks["labels_p25"](int(x)) for x in cl.RANGE])
    assert 0.15 < y.mean() < 0.85, "null task is degenerate"
    assert len(set(y)) == 2, "null task is single-class"
    # label does not depend on x -- that is what makes it a pure null
    assert y.std() > 0

    rows = cl.run_s01(seeds=2, sample_sizes=(364,))
    assert cl.prior_canary(rows)["passed"], cl.prior_canary(rows)
    st = cl.prior_canary_selftest(rows)
    assert st["passed"], st
    # every case must exist and fail; an empty or shrunken suite is a false green
    assert len(st["cases"]) >= 6, st["cases"]
    kinds = {c["kind"] for c in st["cases"]}
    assert kinds == {"row", "expected"}, kinds


def test_gate_bites_on_a_real_leak():
    """A +0.10 shift in mean_prob on a null cell must fail the canary.

    This is the claim Grommet measured against the previous version and found
    false: the old pooled floor swallowed it. Pinned here so it cannot regress.
    """
    rows = cl.run_s01(seeds=2, sample_sizes=(364,))
    assert cl.prior_canary(rows)["passed"]
    for r in rows:
        if r["task"] == "labels_p25" and r["encoding"] == "shuffled":
            r["mean_prob"] = r["mean_prob"] + 0.10
    assert not cl.prior_canary(rows)["passed"]


def test_null_mlp_is_uncalibrated_not_biased():
    """Pins WHY accuracy is not gated against the prior on a null cell.

    Grommet's diagnostic, measured: the MLP learns the base rate and thresholds
    at 0.5, so its predicted-positive rate tracks the true rate (within a
    rounding of the 0.5 cut) rather than the prior. Its accuracy is therefore
    structurally below the prior for a correct model. If this ever stops being
    true, the reason for dropping the accuracy gate has changed and the gate
    should be revisited rather than silently inherited.
    """
    rows = cl.run_s01(seeds=2, sample_sizes=(364,))
    cells = [r for r in rows if r["task"] == "labels_p25"
             and r["encoding"] == "shuffled" and r["learner"] == "mlp"]
    assert cells
    for r in cells:
        assert r["mean_prob"] < r["majority_prior"], r
        assert abs(r["pred_rate"] - (1 - r["majority_prior"])) < 0.12, r


def test_score_emits_majority_prior():
    yt = np.array([0.0, 0.0, 0.0, 1.0])
    row = cl.score(0, "t", 60, "mlp", "binary", np.array([0.5] * 4), yt)
    assert abs(row["majority_prior"] - 0.75) < 1e-12


def test_rope_verdicts():
    assert cl.rope_verdict(0.02, 0.05, 0.01) == "ternary better"
    assert cl.rope_verdict(-0.05, -0.02, 0.01) == "binary better"
    assert cl.rope_verdict(-0.004, 0.006, 0.01) == "negligible difference"
    assert cl.rope_verdict(0.005, 0.015, 0.01) == "undecided"


def test_wilson_interval_bounds():
    lo, hi = cl.wilson(0, 100)
    assert lo == 0.0 and 0 < hi < 5
    lo, hi = cl.wilson(100, 100)
    assert 95 < lo < 100 and abs(hi - 100.0) < 1e-9


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for f in fns:
        f()
        print("ok ", f.__name__)
    print(f"{len(fns)} passed")
